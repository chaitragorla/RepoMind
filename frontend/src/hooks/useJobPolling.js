import { useEffect, useState } from "react";
import { api } from "../services/api";

export function useJobPolling(jobId, repoId, onCompleted) {
  const [job, setJob] = useState(null);
  const [repository, setRepository] = useState(null);
  const [pollError, setPollError] = useState(null);

  useEffect(() => {
    if (!jobId) {
      setJob(null);
      return undefined;
    }

    let cancelled = false;
    let timerId = null;

    const poll = async () => {
      try {
        const [jobData, repoData] = await Promise.all([
          api.getJobStatus(jobId),
          repoId ? api.getRepository(repoId) : Promise.resolve(null),
        ]);
        if (cancelled) return;

        setJob(jobData);
        if (repoData) setRepository(repoData);
        setPollError(null);

        if (jobData.status === "completed" || jobData.status === "failed") {
          if (onCompleted) {
            onCompleted(jobData, repoData);
          }
          return;
        }
        timerId = window.setTimeout(poll, 1000);
      } catch (err) {
        if (cancelled) return;
        setPollError(err.message || "Unable to poll indexing job status.");
        timerId = window.setTimeout(poll, 2000);
      }
    };

    poll();

    return () => {
      cancelled = true;
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
    };
  }, [jobId, repoId, onCompleted]);

  return { job, repository, pollError };
}
