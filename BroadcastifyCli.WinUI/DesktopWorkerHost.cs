using System.Diagnostics;
using System.IO.Pipes;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace BroadcastifyCli.WinUI;

// One non-visual process per Windows account. The handle (not the existence
// of the lock file) owns dispatch. There is no network control endpoint.
internal sealed class DesktopWorkerHost
{
    internal enum Command : byte { Status, Pause, Resume, Quit, Refresh }
    internal sealed record State(int Pid, int Port, bool Sharing, bool Paused, bool Busy, bool Restarting);
    private static string Data => AppSettingsStore.LocalDataDirectory;
    private static string PipeName => "BroadcastifyDesktop-" + Convert.ToHexString(
        SHA256.HashData(Encoding.UTF8.GetBytes(Path.GetFullPath(Data).ToUpperInvariant())))[..24];
    private static string PauseMarker => Path.Combine(Data, "schedules.paused");
    private const string ProbeParent = "BROADCASTIFY_DESKTOP_E2E_WORKER_PARENT";
    private static readonly SemaphoreSlim StartGate = new(1, 1);
    private WorkerClient? _worker;
    private DesktopSettings _settings = new();
    private bool _paused = File.Exists(PauseMarker);
    private bool _reload = true;
    private bool _quit;
    private Task _turn = Task.CompletedTask;
    private CancellationTokenSource _cancel = new();
    private DateTimeOffset _nextCheck;
    private DateTimeOffset _normalCheck;
    private bool _watchSpeakers;
    private readonly DesktopNotices _notices = new();

    internal static async Task<State?> SendAsync(Command command, int timeout = 1500)
    {
        using var connection = new NamedPipeClientStream(".", PipeName, PipeDirection.InOut,
            PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly);
        using var limit = new CancellationTokenSource(timeout);
        try
        {
            await connection.ConnectAsync(limit.Token).ConfigureAwait(false);
            await connection.WriteAsync(new byte[] { (byte)command }, limit.Token).ConfigureAwait(false);
            using var reader = new StreamReader(connection);
            var line = await reader.ReadLineAsync(limit.Token).ConfigureAwait(false);
            if (line is null) return null;
            await connection.WriteAsync(new byte[] { 1 }, limit.Token).ConfigureAwait(false);
            return JsonSerializer.Deserialize<State>(line);
        }
        catch (Exception ex) when (ex is TimeoutException or OperationCanceledException or IOException or JsonException)
        {
            return null;
        }
    }

    internal static async Task<State> AttachAsync()
    {
        await StartGate.WaitAsync().ConfigureAwait(false);
        try
        {
            var state = await SendAsync(Command.Refresh, 700).ConfigureAwait(false);
            if (state is null)
            {
                var launch = new ProcessStartInfo
                {
                    FileName = Environment.ProcessPath!,
                    Arguments = "--desktop-worker",
                    UseShellExecute = false, CreateNoWindow = true,
                    WorkingDirectory = AppContext.BaseDirectory,
                };
                if (!string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(AppSettingsStore.TestDataRootEnvironment)))
                    launch.Environment[ProbeParent] = Environment.ProcessId.ToString();
                using var started = Process.Start(launch)
                    ?? throw new InvalidOperationException("Could not launch the Windows worker.");
            }
            for (var attempt = 0; attempt < 24 && (state is null || state.Port == 0); attempt++)
            {
                await Task.Delay(120).ConfigureAwait(false);
                state = await SendAsync(Command.Status, 500).ConfigureAwait(false);
            }
            return state is { Port: > 0 } ? state :
                throw new InvalidOperationException("The background worker is not ready. Check the sharing port and runtime, then retry.");
        }
        finally { StartGate.Release(); }
    }

    internal static async Task RunAsync()
    {
        Directory.CreateDirectory(Data);
        FileStream ownership;
        try
        {
            ownership = File.Open(Path.Combine(Data, "desktop.worker.lock"), FileMode.OpenOrCreate,
                FileAccess.ReadWrite, FileShare.None);
        }
        catch (IOException ex) when ((ex.HResult & 0xffff) == 32)
        {
            return; // Another launch already owns dispatch and recovery.
        }
        using (ownership)
        {
            var host = new DesktopWorkerHost();
            await host.ServeAsync();
        }
    }

    private async Task ServeAsync()
    {
        // Only isolated probes follow their launcher. A normal window is disposable.
        using var probe = !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(AppSettingsStore.TestDataRootEnvironment))
            && int.TryParse(Environment.GetEnvironmentVariable(ProbeParent), out var pid)
            ? Process.GetProcessById(pid) : null;
        try
        {
            while (!_quit && probe?.HasExited != true)
            {
                if (_turn.IsCompleted)
                {
                    if (_reload || _worker?.MasterAlive != true)
                    {
                        if (_worker is not null) await _worker.ShutdownMasterAsync();
                        _settings = AppSettingsStore.Load();
                        _worker = new WorkerClient(_settings.PythonRuntimePath);
                        _worker.SetLibraryDirectory(_settings.OutputDirectory);
                        await _worker.ConfigureLanNodeAsync(true, _settings.OutputDirectory,
                            _settings.LanSharePort, localOnly: !_settings.LanShareEnabled);
                        await _worker.RecoverFeedSchedulesAsync(CancellationToken.None);
                        _reload = false;
                        _watchSpeakers = false;
                        _nextCheck = DateTimeOffset.MinValue;
                        AppDiagnostics.AppendLifecycle("Background master ready");
                    }
                    if (!_paused && DateTimeOffset.UtcNow >= _nextCheck)
                    {
                        _cancel.Dispose();
                        _cancel = new CancellationTokenSource();
                        _turn = Task.Run(() => DispatchAsync(_worker, _cancel.Token));
                    }
                }
                if (probe is null && _worker is not null && !_reload)
                    _notices.Check(_worker, _settings);
                // Don't advertise the pipe during cold start. A client can time out
                // before the first accept, leaving a broken instance that cannot
                // accept another connection. Never reuse an instance after EOF.
                using var pipe = new NamedPipeServerStream(PipeName, PipeDirection.InOut, 1,
                    PipeTransmissionMode.Byte, PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly);
                using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(2));
                try
                {
                    await pipe.WaitForConnectionAsync(timeout.Token);
                    timeout.CancelAfter(TimeSpan.FromSeconds(2));
                    var buffer = new byte[1];
                    await pipe.ReadExactlyAsync(buffer, timeout.Token);
                    Apply((Command)buffer[0]);
                    var state = new State(Environment.ProcessId, Math.Clamp(_settings.LanSharePort, 1024, 65535),
                        _settings.LanShareEnabled, _paused, !_turn.IsCompleted, _reload);
                    await pipe.WriteAsync(Encoding.UTF8.GetBytes(JsonSerializer.Serialize(state) + "\n"), timeout.Token);
                    await pipe.ReadExactlyAsync(buffer, timeout.Token); // Caller consumed the reply.
                }
                catch (Exception ex) when (ex is IOException or OperationCanceledException)
                { /* An idle pipe or a disconnected window doesn't stop work. */ }
            }
        }
        finally
        {
            _cancel.Cancel();
            await _turn;
            _cancel.Dispose();
            await _notices.StopAsync();
            if (_worker is not null) await _worker.ShutdownMasterAsync();
            AppDiagnostics.AppendLifecycle("Background master stopped");
        }
    }

    private void Apply(Command command)
    {
        switch (command)
        {
            case Command.Pause:
                File.WriteAllText(PauseMarker, "Paused by the user.");
                _paused = true;
                _cancel.Cancel();
                break;
            case Command.Resume:
                File.Delete(PauseMarker);
                _paused = false;
                _watchSpeakers = false;
                _nextCheck = DateTimeOffset.MinValue;
                break;
            case Command.Quit:
                _quit = true;
                break;
            case Command.Refresh:
                var next = AppSettingsStore.Load();
                _reload = _settings.OutputDirectory != next.OutputDirectory
                    || _settings.PythonRuntimePath != next.PythonRuntimePath
                    || _settings.LanShareEnabled != next.LanShareEnabled
                    || _settings.LanSharePort != next.LanSharePort
                    || _settings.PrimaryStorageUrl != next.PrimaryStorageUrl
                    || _settings.NasSpeakerEnabled != next.NasSpeakerEnabled;
                if (_reload && _settings.LanShareEnabled && !next.LanShareEnabled)
                    _cancel.Cancel();
                if (!_reload) _settings = next;
                break;
        }
    }

    private async Task DispatchAsync(WorkerClient client, CancellationToken token)
    {
        var probe = _watchSpeakers && DateTimeOffset.UtcNow < _normalCheck;
        try
        {
            if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable(AppSettingsStore.TestDataRootEnvironment))
                && client.HasConfiguredAccountCredentials)
            {
                string feed = "", day = "";
                if (probe)
                {
                    // Only the local companion checks the bounded NAS spool.
                    // No Python process, archive inventory or provider request while waiting.
                    var ready = await client.SharedJobsRequestAsync("/speakers-ready");
                    feed = ready.GetProperty("feed_id").GetString() ?? "";
                    day = ready.GetProperty("day").GetString() ?? "";
                    if (feed.Length == 0 || day.Length == 0) return;
                }
                var runner = new DesktopScheduleRunner(client, AppSettingsStore.Load());
                await runner.CheckOnceAsync(token, feed, day);
                _watchSpeakers = runner.WatchSpeakers;
            }
        }
        catch (Exception) when (token.IsCancellationRequested) { }
        catch (Exception ex)
        {
            _watchSpeakers = false;
            AppDiagnostics.AppendActivity($"Schedule check will retry ({ex.GetType().Name}).");
        }
        finally
        {
            var now = DateTimeOffset.UtcNow;
            if (!probe) _normalCheck = now.AddMinutes(1);
            _nextCheck = _watchSpeakers && now.AddSeconds(4) < _normalCheck
                ? now.AddSeconds(4) : _normalCheck;
        }
    }
}
