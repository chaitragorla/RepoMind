import React, { useCallback, useEffect, useState } from "react";
import { AlertCircle, BarChart3, CheckCircle2, Play, ShieldAlert } from "lucide-react";
import { api } from "../services/api";
import { formatRelativeDate, formatScore } from "../utils/formatters";

export function EvaluationPage() {
  const [datasets, setDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState("");
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [latestComparison, setLatestComparison] = useState(null);
  const [error, setError] = useState(null);
  const [moduleUnavailable, setModuleUnavailable] = useState(false);

  const loadEvaluationData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [dsList, histList] = await Promise.all([
        api.getEvaluationDatasets(),
        api.getEvaluationHistory(),
      ]);
      setDatasets(dsList || []);
      if (dsList && dsList.length > 0) {
        setSelectedDataset((prev) => prev || dsList[0].name);
      }
      setHistory(histList || []);
      setModuleUnavailable(false);
    } catch (err) {
      if (err.status === 404) {
        setModuleUnavailable(true);
      } else {
        setError(err.message || "Failed to load evaluation data.");
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadEvaluationData();
  }, [loadEvaluationData]);

  const handleRunEvaluation = async () => {
    if (!selectedDataset || running) return;
    setRunning(true);
    setError(null);
    try {
      const result = await api.runEvaluation({
        datasetName: selectedDataset,
        mode: "both",
      });
      setLatestComparison(result);
      const histList = await api.getEvaluationHistory();
      setHistory(histList || []);
    } catch (err) {
      setError(err.message || "Evaluation run failed.");
    } finally {
      setRunning(false);
    }
  };

  const activeDatasetMeta = datasets.find((d) => d.name === selectedDataset);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold text-slate-50">
            Retrieval Evaluation
          </h1>
          <p className="text-sm text-slate-400">
            Compare Vector-only vs Hybrid (BM25 + Vector + RRF) retrieval using
            file+symbol-deduplicated Recall@5 and MRR.
          </p>
        </div>
      </div>

      {moduleUnavailable ? (
        <div className="rounded-xl border border-slate-800 bg-[#0e1424] p-8 text-center space-y-2">
          <BarChart3 className="h-9 w-9 mx-auto text-slate-500" />
          <h2 className="text-base font-semibold text-slate-200">
            Evaluation Backend Not Active Yet
          </h2>
          <p className="text-xs text-slate-400 max-w-md mx-auto">
            The evaluation API endpoints (`/api/evaluation/datasets`, `/api/evaluation/run`, `/api/evaluation/history`) will be wired in Stage 8.
          </p>
        </div>
      ) : (
        <>
          <div className="rounded-xl border border-slate-800/90 bg-[#0e1424] p-5 flex flex-wrap items-end justify-between gap-4">
            <div className="space-y-1.5 flex-1 min-w-[240px]">
              <label
                htmlFor="eval-dataset"
                className="block text-xs font-medium uppercase tracking-wider text-slate-400"
              >
                Benchmark Dataset
              </label>
              <select
                id="eval-dataset"
                value={selectedDataset}
                onChange={(e) => setSelectedDataset(e.target.value)}
                disabled={loading || datasets.length === 0}
                className="w-full rounded-xl border border-slate-700/80 bg-[#080c16] px-3.5 py-2.5 text-sm text-slate-100"
              >
                {datasets.length === 0 && (
                  <option value="">No datasets available</option>
                )}
                {datasets.map((ds) => (
                  <option key={ds.name} value={ds.name}>
                    {ds.name} ({ds.question_count} questions ·{" "}
                    {ds.verified ? "verified" : "unverified"})
                  </option>
                ))}
              </select>
              {activeDatasetMeta && (
                <div className="flex flex-wrap items-center gap-3 pt-1 text-xs text-slate-400">
                  <span className="font-mono">
                    commit: {activeDatasetMeta.commit_sha?.slice(0, 10)}
                  </span>
                  {activeDatasetMeta.verified ? (
                    <span className="inline-flex items-center gap-1 text-emerald-300">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      Verified labels
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-amber-300">
                      <ShieldAlert className="h-3.5 w-3.5" />
                      Unverified draft labels
                    </span>
                  )}
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={handleRunEvaluation}
              disabled={!selectedDataset || running}
              className="inline-flex items-center gap-2 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 px-5 py-2.5 text-sm font-semibold text-white transition-colors cursor-pointer"
            >
              <Play className="h-4 w-4" />
              <span>{running ? "Running Evaluation..." : "Run Evaluation"}</span>
            </button>
          </div>

          {error && (
            <div className="flex items-start gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
              <AlertCircle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          {latestComparison && latestComparison.runs?.length > 0 && (
            <div className="rounded-xl border border-slate-800/90 bg-[#0e1424] overflow-hidden">
              <div className="border-b border-slate-800 px-5 py-3.5">
                <h2 className="text-sm font-semibold text-slate-100">
                  Latest Comparison ({latestComparison.dataset_name})
                </h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-slate-900/70 text-xs uppercase text-slate-400">
                    <tr>
                      <th className="px-5 py-3">Search Method</th>
                      <th className="px-5 py-3">Dataset Size</th>
                      <th className="px-5 py-3">Recall@5</th>
                      <th className="px-5 py-3">MRR</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {latestComparison.runs.map((run) => (
                      <tr key={run.id} className="hover:bg-slate-900/40">
                        <td className="px-5 py-3 font-medium capitalize text-slate-100">
                          {run.search_mode}
                        </td>
                        <td className="px-5 py-3 text-slate-300">
                          {run.dataset_size}
                        </td>
                        <td className="px-5 py-3 font-mono text-blue-300">
                          {formatScore(run.recall_at_5, 4)}
                        </td>
                        <td className="px-5 py-3 font-mono text-violet-300">
                          {formatScore(run.mrr, 4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="rounded-xl border border-slate-800/90 bg-[#0e1424] overflow-hidden">
            <div className="border-b border-slate-800 px-5 py-3.5">
              <h2 className="text-sm font-semibold text-slate-100">
                Evaluation History
              </h2>
            </div>
            {history.length === 0 ? (
              <div className="p-8 text-center text-sm text-slate-500">
                No evaluation runs recorded in SQLite yet.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-slate-900/70 text-xs uppercase text-slate-400">
                    <tr>
                      <th className="px-5 py-3">Dataset</th>
                      <th className="px-5 py-3">Method</th>
                      <th className="px-5 py-3">Size</th>
                      <th className="px-5 py-3">Recall@5</th>
                      <th className="px-5 py-3">MRR</th>
                      <th className="px-5 py-3">Labels</th>
                      <th className="px-5 py-3">Run At</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {history.map((run) => (
                      <tr key={run.id} className="hover:bg-slate-900/40">
                        <td className="px-5 py-3 text-slate-200">
                          {run.dataset_name}
                        </td>
                        <td className="px-5 py-3 capitalize text-slate-300">
                          {run.search_mode}
                        </td>
                        <td className="px-5 py-3 text-slate-300">
                          {run.dataset_size}
                        </td>
                        <td className="px-5 py-3 font-mono text-blue-300">
                          {formatScore(run.recall_at_5, 4)}
                        </td>
                        <td className="px-5 py-3 font-mono text-violet-300">
                          {formatScore(run.mrr, 4)}
                        </td>
                        <td className="px-5 py-3 text-xs">
                          {run.verified ? (
                            <span className="text-emerald-300">verified</span>
                          ) : (
                            <span className="text-amber-300">unverified</span>
                          )}
                        </td>
                        <td className="px-5 py-3 text-xs text-slate-400">
                          {formatRelativeDate(run.created_at)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
