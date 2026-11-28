-- Why a run stopped, as a value the Next step reads, so no code has to read it back from the
-- note. A run that has not stopped, or that is done with nothing owed, is 'none'. The note stays
-- as the human detail.
ALTER TABLE runs ADD COLUMN stop_cause TEXT NOT NULL DEFAULT 'none';

-- Rows written before the column hold only their note, whose wording each writer fixed:
-- `refused: ` is an allowance refusal (of the Report when the run is done), the AllowanceFull
-- texts are an allowance that filled mid-run (mid-Report when done, which is a refusal of the
-- Report too), and a Follow-up's turn never has a Report.
-- Any other note on a run that has not finished is an engine that was down.
UPDATE runs SET stop_cause = CASE
    WHEN note IS NULL THEN 'none'
    WHEN note LIKE 'refused: %'
        THEN CASE WHEN state = 'done' AND kind != 'followup' THEN 'report_refused' ELSE 'allowance' END
    WHEN note LIKE 'interrupted by %' THEN 'interrupted'
    WHEN note LIKE 'Report stopped by %' THEN 'report_interrupted'
    WHEN note = 'its process ended without saving' THEN 'process_ended'
    WHEN note LIKE 'stopped by %' OR note LIKE 'crashed: %' THEN 'crashed'
    WHEN note LIKE 'cannot write the Report to %' THEN 'report_unwritable'
    WHEN note LIKE 'run % has no Report model to write its Report with'
        OR note LIKE 'run % finished before polloi wrote Reports, so it has no Report-model answer to write one from'
        THEN 'no_report_model'
    WHEN note LIKE '% would pass its $% allowance with $% more' OR note LIKE '% reached its $% allowance'
        THEN CASE WHEN state = 'done' AND kind != 'followup' THEN 'report_refused' ELSE 'allowance' END
    WHEN state != 'done' OR kind = 'followup' THEN 'engine_down'
    ELSE 'none'
END;
