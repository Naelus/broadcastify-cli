using System.Text.Json;

namespace BroadcastifyCli.WinUI;

// This is the only recurring dispatcher on Windows. The web coordinator is
// not started on the desktop: it doesn't use Windows Credential Locker or
// the desktop's current-first, pooled acquisition policy.
internal sealed class DesktopScheduleRunner(WorkerClient worker, DesktopSettings settings)
{
    private bool _userCanceled;
    internal bool WatchSpeakers { get; private set; }

    internal async Task CheckOnceAsync(CancellationToken token, string readyFeed = "", string readyDay = "")
    {
        var jobs = await worker.SharedJobsRequestAsync("/active");
        WatchSpeakers = settings.NasSpeakerEnabled &&
            jobs.TryGetProperty("waiting_speakers", out var waiting) && waiting.GetBoolean();
        var active = jobs.GetProperty("jobs").EnumerateArray();
        if (active.Any(row => row.GetProperty("status").GetString() is
            "paused" or "queued" or "running" or "pausing" or "canceling"))
        {
            // A user or follower owns the model. Only run the source producer;
            // never race a foreground download, even on a different account.
            if (readyFeed.Length == 0 && !active.Any(row => row.GetProperty("status").GetString() == "running"
                && row.GetProperty("mode").GetString() == "downloads"))
                await AcquireQueuedLibraryAsync(token);
            return;
        }
        token.ThrowIfCancellationRequested();
        // Don't cancel in the middle of the SQLite claim. Always settle its
        // exact ID, even if Pause/Quit arrived while the worker was claiming.
        var schedule = await worker.ClaimDueFeedScheduleAsync(CancellationToken.None, readyFeed);
        if (schedule is null)
        {
            if (readyFeed.Length > 0) WatchSpeakers = false;
            return;
        }
        FeedScheduleFinishRequest finish;
        try
        {
            token.ThrowIfCancellationRequested();
            var run = await RunScheduledJobAcrossAccountsAsync(schedule, token, readyDay: readyDay);
            WatchSpeakers |= run.Result?.WaitingForSpeakers == true;
            // A label-only pickup cannot complete the parent range: the
            // ordinary turn still owns all coverage and quota decisions.
            var incomplete = readyFeed.Length > 0 ||
                run.Result is { MissingDays.Count: > 0 } or { PendingProcessingDays.Count: > 0 };
            finish = new FeedScheduleFinishRequest
            {
                ScheduleId = schedule.Id,
                DueDate = schedule.DueDate,
                Status = run.WaitingForQuota ? "waiting_quota" : incomplete ? "deferred" : "complete",
                Message = run.WaitingForQuota || (incomplete && run.NextRequestAt.Length > 0)
                    ? run.Message : incomplete ? "Retained work will be rechecked shortly."
                    : "Scheduled feed run completed.",
                NextRequestAt = run.NextRequestAt,
            };
        }
        catch (Exception exception) when (token.IsCancellationRequested || exception is OperationCanceledException)
        {
            await FinishInterruptedAsync(worker, schedule, _userCanceled);
            return;
        }
        catch (Exception exception)
        {
            finish = new FeedScheduleFinishRequest
            {
                ScheduleId = schedule.Id, DueDate = schedule.DueDate, Status = "failed",
                Message = exception.Message,
            };
        }
        await worker.FinishFeedScheduleAsync(finish, CancellationToken.None);
    }

    internal static Task<FeedSchedule?> FinishInterruptedAsync(WorkerClient client,
        FeedSchedule schedule, bool canceledByUser) =>
        client.FinishFeedScheduleAsync(new FeedScheduleFinishRequest
        {
            ScheduleId = schedule.Id, DueDate = schedule.DueDate,
            Status = canceledByUser ? "canceled" : "deferred",
            Message = canceledByUser ? "Scheduled run canceled by the user."
                : "Scheduled run interrupted. Retained work will resume after the safety delay.",
        }, CancellationToken.None);

    private static void AppendLog(string value) => AppDiagnostics.AppendActivity(value);

    private async Task<JobRunResult?> RunAndAnalyzeJobAsync(JobRequest request,
        CancellationToken token, bool analyze, string profile, bool automaticProfilePolicy)
    {
        if (analyze)
        {
            request.AnalysisProvider = settings.AnalysisProvider;
            request.AnalysisModel = settings.AnalysisModel;
            request.AnalysisDevice = settings.AnalysisDevice;
            request.AnalysisEndpoint = settings.AnalysisEndpoint;
            request.AnalysisApiKeyEnvironment = settings.AnalysisApiKeyEnvironment;
            request.CodexCliPath = settings.CodexCliPath;
            request.AllowExternalAnalysis = settings.AllowExternalAnalysis;
        }
        var shared = await worker.BeginSharedJobAsync(request, analyze, profile, automaticProfilePolicy, token, scheduleOwned: true);
        using var scope = worker.ObserveSharedJob(shared);
        var status = "interrupted";
        var error = "";
        try
        {
            if (analyze && settings.RememberAnalysisApiKey &&
                settings.AnalysisProvider is "openai-responses" or "openai-compatible")
                request.AnalysisApiKey = CredentialStore.TryLoadAnalysisKey()?.Secret;
            var result = await worker.RunJobAsync(request, _ => { }, shared?.Token ?? token, profile,
                scheduledAnalysis: analyze ? true : null)
                ?? throw new InvalidOperationException("The worker exited without a completion record.");
            status = result.DownloadLimited ? "waiting_quota"
                : result.PendingProcessingDays.Count > 0 ? "waiting_processing" : "completed";
            return result;
        }
        catch (Exception exception) when (token.IsCancellationRequested || shared?.Token.IsCancellationRequested == true)
        {
            _userCanceled = shared?.Control == "cancel";
            status = _userCanceled ? "canceled" : shared?.Control == "pause" ? "paused" : "interrupted";
            throw new OperationCanceledException("Scheduled work stopped.", exception, token);
        }
        catch (Exception exception)
        {
            status = "failed";
            error = exception.Message;
            throw;
        }
        finally
        {
            request.AnalysisApiKey = null;
            if (shared is not null) await shared.FinishAsync(status, error);
        }
    }

    private async Task<(
        JobRunResult? Result,
        bool WaitingForQuota,
        string NextRequestAt,
        string Message)> RunScheduledJobAcrossAccountsAsync(
        FeedSchedule schedule,
        CancellationToken cancellationToken,
        bool acquisitionOnly = false, string readyDay = "")
    {
        if (readyDay.Length > 0)
        {
            JobRunResult? pickup = null;
            var job = schedule.Job;
            if (job.Transcribe && job.Diarize && job.Combine
                && string.CompareOrdinal(readyDay, job.StartDate) >= 0
                && string.CompareOrdinal(readyDay, job.EndDate) <= 0)
            {
                var pooled = schedule.AccountProfileId.Equals("automatic", StringComparison.OrdinalIgnoreCase);
                var profile = pooled ? worker.AvailableAccountProfileIds().FirstOrDefault() ?? "default"
                    : schedule.AccountProfileId;
                pickup = await RunAndAnalyzeJobAsync(job with
                {
                    StartDate = readyDay, EndDate = readyDay, MaxProcessingDays = 1,
                    LocalOnly = true, KeepOriginals = true,
                }, cancellationToken, schedule.Analyze, profile, pooled);
            }
            return (pickup, false, DateTimeOffset.UtcNow.AddSeconds(4).ToString("O"),
                "Local speaker pickup finished; the next regular turn checks remaining coverage.");
        }
        var currentVerified = false;
        if (!acquisitionOnly)
        {
            var today = DateTime.Today;
            var followed = await worker.ListFeedSchedulesAsync(cancellationToken);
            AppendLog("Checking current coverage for every followed feed before historical catch-up. Third and later accounts keep a request reserve for today and the previous two days.");
            foreach (var recent in followed.Where(value => value.Enabled))
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (schedule.VerifiedRecentFeeds.Contains(recent.FeedId))
                {
                    if (recent.FeedId == schedule.FeedId) currentVerified = true;
                    continue;
                }
                var current = recent with
                {
                    AccountProfileId = "automatic",
                    Analyze = false,
                    Job = recent.Job with
                    {
                        FeedId = recent.FeedId,
                        FeedName = recent.FeedName,
                        StartDate = today.AddDays(-2).ToString("yyyy-MM-dd"),
                        EndDate = today.ToString("yyyy-MM-dd"),
                        OutputDirectory = settings.OutputDirectory,
                        Combine = false,
                        Transcribe = false,
                        Diarize = false,
                    },
                };
                AppendLog($"Current coverage: {recent.FeedName} — today and the previous two days.");
                var coverage = await RunScheduledJobAcrossAccountsAsync(
                    current, cancellationToken, acquisitionOnly: true);
                if (recent.FeedId == schedule.FeedId)
                    currentVerified = !coverage.WaitingForQuota && coverage.Result?.MissingDays.Count == 0;
            }
        }
        var automatic = string.Equals(
            schedule.AccountProfileId,
            "automatic",
            StringComparison.OrdinalIgnoreCase);
        IReadOnlyList<string> profileIds = automatic && worker.AuthorizedAccountPoolEnabled
            ? worker.AvailableAccountProfileIds()
            : new[]
            {
                automatic ? "default" : schedule.AccountProfileId,
            };
        var processingJob = schedule.Job with
        {
            MaxProcessingDays = 1,
            LocalOnly = true,
            KeepOriginals = true,
        };
        var acquisitionJob = schedule.Job with
        {
            Combine = false,
            Transcribe = false,
            Diarize = false,
            DownloadJobs = 1,
            MaxProcessingDays = null,
            LocalOnly = false,
            ReuseCompletedSources = true,
        };
        // A fresh recent snapshot plus verified historical files fully cover
        // this claim. Don't launch a second, multi-month acquisition worker.
        var covered = currentVerified && schedule.VerifiedHistory;
        var statuses = covered ? new List<ArchiveQuotaStatus>()
            : await worker.GetArchiveQuotaStatusesAsync(cancellationToken, profileIds);
        var eligible = statuses
            .Where(value => value.Available && (!value.CurrentOnly || (acquisitionOnly && DateTime.Parse(schedule.Job.StartDate).Date >= DateTime.Today.AddDays(-2))))
            .OrderByDescending(value => value.Remaining)
            .ThenBy(value => value.AccountProfileId, StringComparer.OrdinalIgnoreCase)
            .ToList();
        JobRunResult? lastResult = covered ? new JobRunResult() : null;
        Exception? lastFailure = null;
        string? processingProfileId = null;
        foreach (var status in eligible)
        {
            try
            {
                AppendLog(
                    $"Scheduled catch-up acquisition is using account profile {status.AccountProfileId} "
                    + $"({status.Remaining}/{status.AutomatedLimit} automated requests available)."
                );
                lastResult = await RunAndAnalyzeJobAsync(
                    acquisitionJob,
                    cancellationToken,
                    false,
                    status.AccountProfileId,
                    automaticProfilePolicy: automatic);
                processingProfileId = status.AccountProfileId;
                if (lastResult?.DownloadLimited != true)
                {
                    break;
                }
                var refreshed = await worker.GetArchiveQuotaStatusAsync(
                    CancellationToken.None,
                    status.AccountProfileId);
                if (refreshed is not null)
                {
                    statuses.RemoveAll(value => value.AccountProfileId.Equals(
                        refreshed.AccountProfileId,
                        StringComparison.OrdinalIgnoreCase));
                    statuses.Add(refreshed);
                }
                if (!automatic || !worker.AuthorizedAccountPoolEnabled)
                {
                    break;
                }
                AppendLog(
                    $"Account profile {status.AccountProfileId} reached its rolling boundary; "
                    + "continuing retained missing days on the next eligible authorized profile.");
            }
            catch (InvalidOperationException exception)
                when (automatic
                    && worker.AuthorizedAccountPoolEnabled
                    && IsAccountAuthenticationFailure(exception.Message))
            {
                lastFailure = exception;
                AppendLog(
                    $"Account profile {status.AccountProfileId} could not authenticate; "
                    + "trying the next authorized profile without discarding retained work.");
            }
        }
        if (lastResult is null && lastFailure is not null) throw lastFailure;
        if (acquisitionOnly)
        {
            return (lastResult, lastResult?.DownloadLimited ?? eligible.Count == 0, "",
                "Current coverage acquisition pass finished; retained processing remains queued.");
        }
        if (lastResult is not null || eligible.Count == 0)
        {
            // A local-only result cannot clear an unfinished acquisition pass.
            var acquisitionLimited = lastResult?.DownloadLimited == true || eligible.Count == 0 && !covered;
            processingProfileId ??= profileIds.FirstOrDefault() ?? "default";
            // Reuse the same verified plan when this feed had no missing
            // downloads. A full Library audit is expensive on long schedules.
            var retainedPlan = await worker.GetLibraryResumePlanAsync(
                settings.OutputDirectory, cancellationToken, dispatch: true);
            acquisitionLimited |= await AcquireQueuedLibraryAsync(cancellationToken, plan: retainedPlan);
            if (!processingJob.Transcribe && !schedule.Analyze)
            {
                // Downloads-only mode must not traverse the entire retained
                // range again as a local processing job.
                return (lastResult, acquisitionLimited, "", "Downloads-only pass finished; model processing is paused.");
            }
            if (retainedPlan.Days.Any(day => day.FeedId == schedule.FeedId && day.NeedsNetwork))
            {
                retainedPlan = await worker.GetLibraryResumePlanAsync(
                    settings.OutputDirectory, cancellationToken, schedule.FeedId,
                    schedule.Job.StartDate, schedule.Job.EndDate, dispatch: true);
            }
            var nextLocalDay = retainedPlan.Days
                .Where(day => day.FeedId == schedule.FeedId && day.NeedsLocalProcessing
                    && !day.AutomaticProcessingDeferred
                    && string.CompareOrdinal(day.ArchiveDate, processingJob.StartDate) >= 0
                    && string.CompareOrdinal(day.ArchiveDate, processingJob.EndDate) <= 0)
                .OrderBy(day => day.ArchiveDate, StringComparer.Ordinal)
                .FirstOrDefault();
            if (nextLocalDay is null)
            {
                var batched = retainedPlan.Days.Where(day =>
                    day.FeedId == schedule.FeedId && day.NeedsLocalProcessing
                    && day.AutomaticProcessingDeferred
                    && string.CompareOrdinal(day.ArchiveDate, processingJob.StartDate) >= 0
                    && string.CompareOrdinal(day.ArchiveDate, processingJob.EndDate) <= 0).ToList();
                if (batched.Count > 0)
                {
                    lastResult ??= new JobRunResult();
                    foreach (var day in batched)
                    {
                        if (!lastResult.PendingProcessingDays.Contains(day.ArchiveDate))
                            lastResult.PendingProcessingDays.Add(day.ArchiveDate);
                        AppendLog($"New audio for {day.FeedName} on {day.ArchiveDate} is retained. Next automatic speaker/transcript update: {day.AutomaticProcessingNotBefore}. Finish locally can update it now.");
                    }
                }
                if (batched.Count > 0 && !acquisitionLimited && lastResult?.MissingDays.Count == 0)
                {
                    var due = batched.Min(day => DateTimeOffset.Parse(day.AutomaticProcessingNotBefore));
                    return (lastResult, false, due.ToString("O"),
                        $"Audio retained. Next automatic speaker/transcript update: {due.LocalDateTime:g}. Source checks continue.");
                }
                return (lastResult, acquisitionLimited, "", "No retained model work is ready; acquisition will resume when eligible.");
            }
            // A bounded pass completes one unfinished day. Previously every
            // pass combined/scanned the full historical range before analyzing
            // its newest unfinished day, allowing growing days to starve it.
            processingJob = processingJob with
            {
                StartDate = nextLocalDay.ArchiveDate,
                EndDate = nextLocalDay.ArchiveDate,
            };
            AppendLog(
                "Processing retained audio locally; a separate sequential acquisition pass "
                + "will keep checking available account allowance while model work continues.");
            using var acquisitionCancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var acquisition = ContinueScheduledAcquisitionAsync(acquisitionCancellation.Token);
            try
            {
                lastResult = await RunAndAnalyzeJobAsync(
                    processingJob,
                    cancellationToken,
                    schedule.Analyze,
                    processingProfileId,
                    automaticProfilePolicy: automatic);
                if (lastResult is not null)
                {
                    // Narrowing the worker range must not finalize the saved
                    // schedule while other retained days still need a turn.
                    var remainingPlan = await worker.GetLibraryResumePlanAsync(
                        settings.OutputDirectory, cancellationToken, schedule.FeedId,
                        schedule.Job.StartDate, schedule.Job.EndDate, dispatch: true);
                    foreach (var remaining in remainingPlan.Days.Where(day =>
                        day.FeedId == schedule.FeedId && day.NeedsLocalProcessing
                        && string.CompareOrdinal(day.ArchiveDate, schedule.Job.StartDate) >= 0
                        && string.CompareOrdinal(day.ArchiveDate, schedule.Job.EndDate) <= 0))
                    {
                        if (!lastResult.PendingProcessingDays.Contains(remaining.ArchiveDate))
                        {
                            lastResult.PendingProcessingDays.Add(remaining.ArchiveDate);
                        }
                    }
                }
            }
            finally
            {
                // Do not let this producer survive into the next foreground acquisition pass.
                acquisitionCancellation.Cancel();
                await acquisition;
            }
            if (!acquisitionLimited && lastResult?.DownloadLimited != true)
            {
                if (lastResult is { WaitingForSpeakers: true, MissingDays.Count: 0 })
                {
                    return (lastResult, false, DateTimeOffset.UtcNow.AddSeconds(4).ToString("O"),
                        "NAS labeling speakers. Watching this recording for completed labels.");
                }
                return (
                    lastResult,
                    false,
                    "",
                    $"Scheduled feed run completed after pooled acquisition with account profile {processingProfileId}.");
            }
            var refreshed = await worker.GetArchiveQuotaStatusAsync(
                CancellationToken.None,
                processingProfileId);
            if (refreshed is not null)
            {
                statuses.RemoveAll(value => value.AccountProfileId.Equals(
                    refreshed.AccountProfileId,
                    StringComparison.OrdinalIgnoreCase));
                statuses.Add(refreshed);
            }
        }
        var nextRequestAt = statuses
            .Select(value => DateTimeOffset.TryParse(
                value.NextRequestAt,
                out var parsed)
                ? parsed
                : (DateTimeOffset?)null)
            .Where(value => value is not null)
            .OrderBy(value => value)
            .FirstOrDefault()
            ?.ToString("O") ?? "";
        var accountCount = profileIds.Count;
        var message = automatic && worker.AuthorizedAccountPoolEnabled
            ? $"Catch-up is waiting for eligible allowance across {accountCount} authorized account profile{(accountCount == 1 ? "" : "s")}; reserved recent coverage can continue."
            : $"Account profile {profileIds[0]} is waiting for its next rolling archive-request slot.";
        return (lastResult, true, nextRequestAt, message);
    }

    private async Task<bool> AcquireQueuedLibraryAsync(CancellationToken token, LibraryResumePlan? plan = null)
    {
        plan ??= await worker.GetLibraryResumePlanAsync(settings.OutputDirectory, token, dispatch: true);
        var queued = plan.Feeds.Where(f => f.Scheduled || f.CatchUpSaved)
            .Select(f => f.FeedId).ToHashSet(StringComparer.Ordinal);
        return await AcquireLibraryDaysAsync(plan.Days.Where(day => queued.Contains(day.FeedId)), token);
    }

    internal async Task<bool> AcquireLibraryDaysAsync(IEnumerable<LibraryDay> days, CancellationToken token)
    {
        var waiting = false;
        foreach (var day in days.Where(d => d.NeedsNetwork)
            .OrderByDescending(d => d.ArchiveDate, StringComparer.Ordinal)
            .ThenBy(d => d.FeedId, StringComparer.Ordinal))
        {
            token.ThrowIfCancellationRequested();
            var isRecent = DateTime.Parse(day.ArchiveDate).Date >= DateTime.Today.AddDays(-2);
            var source = new FeedSchedule
            {
                FeedId = day.FeedId, FeedName = day.FeedName, AccountProfileId = "automatic",
                Job = new JobRequest
                {
                    FeedId = day.FeedId, FeedName = day.FeedName,
                    StartDate = day.ArchiveDate, EndDate = day.ArchiveDate,
                    OutputDirectory = settings.OutputDirectory,
                    LanSyncEnabled = settings.LanSyncEnabled, LanDiscoveryEnabled = settings.LanDiscoveryEnabled,
                    LanPeerUrls = settings.LanPeerUrls.Split(['\r','\n',',',';',' ','\t'],
                        StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).ToList(),
                },
            };
            var run = await RunScheduledJobAcrossAccountsAsync(source, token, acquisitionOnly: true);
            waiting |= run.WaitingForQuota;
            if (run.WaitingForQuota && !isRecent) break;
        }
        return waiting;
    }

    private async Task ContinueScheduledAcquisitionAsync(CancellationToken token)
    {
        try
        {
            using var cadence = new PeriodicTimer(TimeSpan.FromMinutes(1));
            while (await cadence.WaitForNextTickAsync(token))
            {
                try { await AcquireQueuedLibraryAsync(token); }
                catch (Exception ex) when (!token.IsCancellationRequested)
                { AppendLog($"Background acquisition will retry: {ex.Message}"); }
            }
        }
        catch (Exception) when (token.IsCancellationRequested) { }
    }

    private static bool IsAccountAuthenticationFailure(string message)
    {
        var normalized = message.ToLowerInvariant();
        return normalized.Contains("authentication")
            || normalized.Contains("sign in")
            || normalized.Contains("login")
            || normalized.Contains("credentials")
            || normalized.Contains("premium archive access");
    }

}
