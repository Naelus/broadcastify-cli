using System.Text.Json;
using Microsoft.Windows.AppNotifications;
using Microsoft.Windows.AppNotifications.Builder;

namespace BroadcastifyCli.WinUI;

// Independently of the acquisition loop, keep a short baseline of opaque event
// IDs. New sessions, enabling notifications and quiet hours never replay a backlog.
internal sealed class DesktopNotices
{
    private DateTimeOffset _nextCheck;
    private Task _poll = Task.CompletedTask;
    private string? _root;
    private bool _registered;
    private int _missed;
    private int _missedStorage;
    private HashSet<string>? _previous;

    internal void Check(WorkerClient client, DesktopSettings settings)
    {
        if (!_poll.IsCompleted) return;
        if (!settings.OperationalAlerts || settings.OutputDirectory != _root)
        {
            _root = settings.OutputDirectory;
            _previous = null;
            _missed = _missedStorage = 0;
            _nextCheck = default;
        }
        if (!settings.OperationalAlerts || DateTimeOffset.UtcNow < _nextCheck) return;
        _nextCheck = DateTimeOffset.UtcNow.AddMinutes(1);
        _poll = Task.Run(async () =>
        {
            JsonElement? status = null;
            try { status = await client.SharedJobsRequestAsync("/notices?storage=1"); }
            catch (Exception) { /* Only repeated failed probes warrant a notice. */ }
            try
            {
                var current = AppSettingsStore.Load();
                if (!current.OperationalAlerts || current.OutputDirectory != _root) return;
                var message = Observe(status, current.QuietAlertsAtNight, DateTime.Now.Hour);
                if (message is null || !AppNotificationManager.IsSupported()) return;
                var manager = AppNotificationManager.Default;
                if (!_registered)
                {
                    manager.Register();
                    _registered = true;
                }
                manager.Show(new AppNotificationBuilder().AddText("Broadcastify Desktop")
                    .AddText(message).BuildNotification());
            }
            catch (Exception ex)
            {
                AppDiagnostics.AppendActivity($"Windows alerts unavailable ({ex.GetType().Name}). Open System activity for details.");
            }
        });
    }

    internal string? Observe(JsonElement? status, bool quietAtNight, int hour)
    {
        var quiet = quietAtNight && (hour >= 22 || hour < 7);
        if (status is not { } data)
            return ++_missed == 2 && !quiet ? "The Windows job service is not responding." : null;
        _missed = 0;
        var offline = data.TryGetProperty("storage", out var storage) && storage.ValueKind == JsonValueKind.False;
        _missedStorage = offline ? _missedStorage + 1 : 0;
        var current = new HashSet<string>();
        bool failure = false, complete = false, reports = false;
        foreach (var item in data.GetProperty("items").EnumerateArray())
        {
            var key = item.GetProperty("key").GetString()!;
            current.Add(key);
            if (_previous is null || _previous.Contains(key)) continue;
            switch (item.GetProperty("kind").GetString())
            {
                case "failure" or "attention": failure = true; break;
                case "complete": complete = true; break;
                case "reports": reports = true; break;
            }
        }
        _previous = current;
        if (quiet) return null;
        if (_missedStorage == 2) return "Primary NAS not responding. Windows is retaining the working copy.";
        if (failure) return "A job needs attention. Check System activity.";
        if (complete) return "Requested archive work finished. Check Jobs for coverage.";
        if (reports) return "Updated reports are available in Review & Ask.";
        return null;
    }

    internal async Task StopAsync()
    {
        await _poll;
        if (!_registered) return;
        try { AppNotificationManager.Default.Unregister(); }
        catch (Exception) { /* Notification teardown must not block a clean stop. */ }
    }
}
