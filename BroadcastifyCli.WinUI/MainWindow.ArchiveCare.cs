using System.Text.Json;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.Media.Core;
using Windows.Media.Playback;

namespace BroadcastifyCli.WinUI;

public sealed partial class MainWindow
{
    private JsonElement[] _careDays = [];
    private string _careRoot = "";
    private string _careFolder = "";
    private string _careRecording = "";
    private JsonElement[] _careCuts = [];
    private MediaPlayer? _carePlayer;
    private MediaSource? _careSource;
    private FileStream? _careStream;
    private DateTimeOffset _nextNoticeRead;
    private CancellationTokenSource? _auditCancellation;

    private void CareStop_Click(object sender, RoutedEventArgs e) => _auditCancellation?.Cancel();

    private void ArchiveCare_Collapsed(Expander sender, ExpanderCollapsedEventArgs args) => StopCarePlayback();
    private void CareCut_SelectionChanged(object sender, SelectionChangedEventArgs args) => StopCarePlayback();

    private void StopCarePlayback()
    {
        if (_carePlayer is { } player)
        {
            _carePlayer = null;
            player.Pause();
            player.Source = null;
            player.Dispose();
        }
        _careSource?.Dispose();
        _careSource = null;
        _careStream?.Dispose();
        _careStream = null;
        if (CarePlaying is not null) CarePlaying.Text = "";
    }

    private static string CareTime(double seconds)
    {
        var offset = TimeSpan.FromSeconds(seconds);
        return $"{(int)offset.TotalHours:D2}:{offset.Minutes:D2}:{offset.Seconds:D2}";
    }

    private void CareListen_Click(object sender, RoutedEventArgs args)
    {
        StopCarePlayback();
        var index = CareCut.SelectedIndex;
        if (sender is not Button { Tag: string side } || index < 0 || index >= _careCuts.Length) return;
        void Finish(MediaPlayer player, string message) => DispatcherQueue.TryEnqueue(() =>
        {
            if (_windowClosed || player != _carePlayer) return;
            StopCarePlayback();
            CarePlaying.Text = message;
        });
        try
        {
            if (_careRoot != PersistedOutputDirectory()) throw new InvalidOperationException("Check this library again.");
            var preview = side == "preview";
            var path = preview ? Path.Combine(_careFolder, Path.GetFileName(_careRecording)) : _careRecording;
            var at = _careCuts[index].GetProperty(side + "_at").GetDouble();
            _careStream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
            _careSource = MediaSource.CreateFromStream(_careStream.AsRandomAccessStream(), "audio/mpeg");
            var player = _carePlayer = new MediaPlayer();
            player.MediaEnded += (p, _) => Finish(p, "Sample finished.");
            player.MediaFailed += (p, _) => Finish(p, "Could not play this sample. Check the recording.");
            player.Source = new MediaPlaybackItem(_careSource, TimeSpan.FromSeconds(Math.Max(0, at - 6)), TimeSpan.FromSeconds(24));
            CarePlaying.Text = $"Playing {side} · change near {CareTime(at)}";
            player.Play();
        }
        catch (Exception ex)
        {
            StopCarePlayback();
            CarePlaying.Text = ex.Message;
        }
    }

    private async Task ShowRecentNoticesAsync()
    {
        if (_worker is null || WorkerClient.IsPreview || DateTimeOffset.UtcNow < _nextNoticeRead) return;
        _nextNoticeRead = DateTimeOffset.UtcNow.AddSeconds(45);
        try
        {
            var data = await _worker.SharedJobsRequestAsync("/notices");
            var lines = data.GetProperty("items").EnumerateArray().Take(8).Select(row =>
                $"{row.GetProperty("at").GetDateTimeOffset().ToLocalTime():g} · Feed {row.GetProperty("feed")} · {row.GetProperty("message")}");
            NoticeHistory.Text = string.Join("\n\n", lines.DefaultIfEmpty("No recent alerts."));
        }
        catch (Exception) { NoticeHistory.Text = "Windows job history is unavailable. Reconnecting…"; }
    }

    private static string DayLabel(JsonElement row)
    {
        string status = row.GetProperty("version").GetInt32() switch
        {
            2 => "Legacy joins",
            3 => "Current format",
            _ => row.GetProperty("recent").GetBoolean() ? "Growing" : "Check files",
        };
        if (row.GetProperty("missing").GetInt32() > 0) status = "Missing originals";
        else if (row.TryGetProperty("missing_result", out var absent) && absent.GetInt32() > 0)
            status = "Missing recording or transcript";
        else if (row.TryGetProperty("difference_seconds", out var difference))
            status = $"{difference}s · {row.GetProperty("uncertain")} uncertain";
        else if (row.TryGetProperty("skipped", out _)) status = "Skipped · check files";
        else if (row.TryGetProperty("backup", out var backup)) status = backup.GetString() ?? status;
        if (row.TryGetProperty("originals", out var originals))
            status = $"{originals.GetString()} · {status}";
        return $"{row.GetProperty("day")} · {row.GetProperty("feed")} · {status}";
    }

    private void CareDay_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (CareActions is null) return;
        StopCarePlayback();
        CareCompare.Visibility = Visibility.Collapsed;
        CareActions.Visibility = CarePreview.Visibility = CareOpen.Visibility = Visibility.Collapsed;
        CareResult.Text = "";
        var index = CareDay.SelectedIndex;
        if (index < 0 || index >= _careDays.Length) return;
        var day = _careDays[index];
        var missing = day.GetProperty("missing").GetInt32();
        var receipt = day.GetProperty("receipt").GetString();
        var confirmed = string.IsNullOrEmpty(receipt)
            ? "No current NAS receipt. This does not mean the copy is missing."
            : $"Last publication confirmed by NAS: {receipt}. Originals checked separately.";
        CareResult.Text = $"{missing} missing of {day.GetProperty("blocks")} referenced blocks. {confirmed}";
        if (day.TryGetProperty("originals", out var originals))
            CareResult.Text += $"\n{originals.GetString()}.";
        if (day.GetProperty("version").GetInt32() == 0)
        {
            CareResult.Text = "Recording not ready for inspection. Check Library for new blocks or incomplete files.";
            return;
        }
        CareActions.Visibility = Visibility.Visible;
        CareRestore.Visibility = day.TryGetProperty("missing_result", out var absent) && absent.GetInt32() > 0
            ? Visibility.Visible : Visibility.Collapsed;
        CareRecover.Visibility = missing > 0 && !day.GetProperty("recent").GetBoolean()
            ? Visibility.Visible : Visibility.Collapsed;
    }

    private async void ArchiveCare_Click(object sender, RoutedEventArgs e)
    {
        if (_worker is null || WorkerClient.IsPreview || !CareControls.IsEnabled ||
            sender is not Button { Tag: string action }) return;
        CareControls.IsEnabled = false;
        StopCarePlayback();
        CareCompare.Visibility = Visibility.Collapsed;
        CareOpen.Visibility = Visibility.Collapsed;
        try
        {
            var root = PersistedOutputDirectory();
            var keep = int.Parse((string)((ComboBoxItem)CareRetention.SelectedItem).Tag);
            var selection = CareDay.SelectedIndex;
            var day = selection >= 0 ? _careDays[selection] : default;
            var bulk = action is "audit" or "backups" or "originals";
            if (action != "inventory" && (root != _careRoot || (selection < 0 && !bulk)))
                throw new InvalidOperationException("Check this library first.");
            if (bulk || action == "inventory")
            {
                // A stopped or failed refresh must not leave a stale positive check on screen.
                CareDay.SelectedIndex = -1;
                CareDay.ItemsSource = null;
                _careDays = [];
                CareSummary.Text = "";
            }
            if (bulk)
            {
                _auditCancellation = new();
                CareStop.Visibility = Visibility.Visible;
            }
            var token = _auditCancellation?.Token ?? CancellationToken.None;
            CareResult.Text = action switch
            {
                "inventory" => "Reading local timelines and publication receipts…",
                "audit" => "Starting the local audio check…",
                "backups" => "Checking retained days on the primary NAS…",
                "originals" => $"Checking originals older than the {keep}-day window on both hosts…",
                "preview" => "Preparing a separate recording for review…",
                "recover" => "Verifying and retrieving missing originals…",
                "restore" => "Checking the exact saved timeline, audio and transcript before restoration…",
                "compare" => "Checking original files against the primary NAS…",
                _ => "Checking the actual audio at each join…",
            };
            var result = await _worker.ArchiveCareAsync(root, new
            {
                action, keep_days = keep,
                feed = selection >= 0 ? day.GetProperty("feed").GetString() : "",
                day = selection >= 0 ? day.GetProperty("day").GetString() : "",
            }, token, (done, total) => DispatcherQueue.TryEnqueue(() =>
            {
                if (!_windowClosed && _auditCancellation?.Token == token)
                    CareResult.Text = $"Checked {done} of {total} older days…";
            }));
            if (_windowClosed) return;
            if (root != PersistedOutputDirectory()) throw new InvalidOperationException("The library changed. Check it again.");
            if (action == "inventory" || bulk)
            {
                _careRoot = root;
                CareDay.SelectedIndex = -1;
                _careDays = result.GetProperty("days").EnumerateArray().ToArray();
                CareDay.ItemsSource = _careDays.Select(DayLabel).ToArray();
                CareSummary.Text = $"{_careDays.Length} recordings · {result.GetProperty("legacy")} legacy · " +
                    $"{result.GetProperty("needs_review")} older days needing a file check · {result.GetProperty("receipts")} NAS receipts.\n" +
                    $"{result.GetProperty("outside_bytes").GetInt64() / 1073741824d:F2} GiB of original blocks outside {keep} days. " +
                    "Estimate only, not verified space to reclaim.";
                var legacyBytes = _careDays.Where(r => r.GetProperty("version").GetInt32() == 2 &&
                    !r.GetProperty("recent").GetBoolean()).Sum(r => r.GetProperty("size").GetInt64());
                CareAuditHint.Visibility = CareAudit.Visibility = legacyBytes > 0 ? Visibility.Visible : Visibility.Collapsed;
                BackupChecks.Visibility = _careDays.Any(r => !r.GetProperty("recent").GetBoolean())
                    && !string.IsNullOrWhiteSpace(AppSettingsStore.Load().PrimaryStorageUrl)
                        ? Visibility.Visible : Visibility.Collapsed;
                CareAuditHint.Text = $"Reads up to {legacyBytes / 1073741824d:F2} GiB once. Leaves recent days and saved work alone.";
                if (action == "audit")
                    CareSummary.Text += $"\nChecked {result.GetProperty("audited")} days; {result.GetProperty("skipped")} skipped. " +
                        $"{result.GetProperty("differences")} differences in {result.GetProperty("verified")} verified joins; " +
                        $"{result.GetProperty("uncertain")} uncertain. Largest total timing differences first.";
                if (action == "backups")
                    CareSummary.Text += $"\nVerified {result.GetProperty("verified")} NAS days, including " +
                        $"{result.GetProperty("published")} with Windows publications. " +
                        $"{result.GetProperty("rejected")} need review; {result.GetProperty("unchecked")} not checked. " +
                        "Problem days are listed first. Original blocks are checked separately.";
                if (action == "originals")
                    CareSummary.Text += $"\nOutside the window: {result.GetProperty("verified")} days verified " +
                        $"({result.GetProperty("verified_blocks")} blocks, {result.GetProperty("verified_bytes").GetInt64() / 1073741824d:F2} GiB). " +
                        $"{result.GetProperty("no_proof")} matched without completion proof; " +
                        $"{result.GetProperty("rejected")} incomplete or different. Review flagged days first.";
                CareResult.Text = _careDays.Length == 0 ? "No recordings found." : "Select a day to inspect.";
                return;
            }
            if (result.TryGetProperty("restored", out var restored))
            {
                CareDay.SelectedIndex = -1;
                _careDays = [];
                CareDay.ItemsSource = null;
                CareSummary.Text = "Run Check library to refresh the file counts.";
                CareRestore.Visibility = Visibility.Collapsed;
                CareResult.Text = $"Restored {restored} verified files from the NAS. Refresh Library to see this day.";
                return;
            }
            if (result.TryGetProperty("preview", out var folder))
            {
                _careFolder = folder.GetString()!;
                CareOpen.Visibility = Visibility.Visible;
            }
            if (result.TryGetProperty("recovered", out var count))
            {
                CareResult.Text = $"Verified {count} missing originals in a separate recovery folder. Live files unchanged.";
                return;
            }
            var changes = result.GetProperty("changes").GetArrayLength();
            var legacy = result.GetProperty("version").GetInt32() == 2;
            CarePreview.Visibility = legacy && changes > 0 && !day.GetProperty("recent").GetBoolean()
                ? Visibility.Visible : Visibility.Collapsed;
            CareResult.Text = legacy
                ? $"{changes} differences in {result.GetProperty("verified")} proven joins; {result.GetProperty("uncertain")} uncertain. " +
                  $"Estimated {result.GetProperty("short_seconds")}s cut short, {result.GetProperty("repeat_seconds")}s repeated. These are audio estimates, not speech counts."
                : "This recording uses the content-based timeline. No legacy clock cuts to inspect.";
            if (result.TryGetProperty("matched", out var matched))
                CareResult.Text += $"\nNAS: {matched}/{result.GetProperty("blocks")} original file hashes matched, " +
                    $"{result.GetProperty("absent")} missing, {result.GetProperty("conflicting")} conflicting, {result.GetProperty("extra")} extra. " +
                    (result.GetProperty("complete").GetBoolean() ? "Complete set verified." : "No matching day completion proof.");
            if (action == "preview")
            {
                if (result.TryGetProperty("recording", out var recording))
                {
                    _careRecording = recording.GetString()!;
                    _careCuts = result.GetProperty("changes").EnumerateArray()
                        .OrderByDescending(c => Math.Abs(c.GetProperty("delta_seconds").GetDouble())).ToArray();
                    CareCut.ItemsSource = _careCuts.Select(c =>
                    {
                        var delta = c.GetProperty("delta_seconds").GetDouble();
                        var time = CareTime(c.GetProperty("original_at").GetDouble());
                        return $"{time} · {Math.Abs(delta):0.##}s {(delta > 0 ? "cut short" : "repeated")}";
                    }).ToArray();
                    CareCut.SelectedIndex = 0;
                    CareCompare.Visibility = Visibility.Visible;
                }
                CareResult.Text += "\nSeparate preview ready. The original is unchanged. ";
                CareResult.Text += result.GetProperty("decode").GetString() switch
                {
                    "clean" => "Full decode passed.",
                    "source_warning" => "Playback warning also present in an original block. Listen before relying on it.",
                    _ => "The preview produced a decoder warning. Review playback before using it.",
                };
            }
        }
        catch (OperationCanceledException) { if (!_windowClosed) CareResult.Text = "Check stopped. No recordings changed."; }
        catch (Exception ex) { if (!_windowClosed) CareResult.Text = ex.Message; }
        finally
        {
            _auditCancellation?.Dispose();
            _auditCancellation = null;
            if (!_windowClosed)
            {
                CareStop.Visibility = Visibility.Collapsed;
                CareControls.IsEnabled = true;
            }
        }
    }

    private async void CareOpen_Click(object sender, RoutedEventArgs e) =>
        await OpenAboutFolderAsync("Could not open review folder", _careFolder);
}
