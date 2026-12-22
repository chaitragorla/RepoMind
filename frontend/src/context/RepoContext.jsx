import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "../services/api";

const RepoContext = createContext(null);

function parseHashRoute() {
  const hash = (window.location.hash || "#/").replace(/^#/, "");
  if (hash.startsWith("/add")) {
    return { page: "add", repoId: null };
  }
  if (hash.startsWith("/evaluation")) {
    return { page: "evaluation", repoId: null };
  }
  if (hash.startsWith("/workspace")) {
    const parts = hash.split("/").filter(Boolean);
    return { page: "workspace", repoId: parts[1] ? decodeURIComponent(parts[1]) : null };
  }
  return { page: "dashboard", repoId: null };
}

export function RepoProvider({ children }) {
  const initialRoute = parseHashRoute();
  const [page, setPage] = useState(initialRoute.page);
  const [selectedRepoId, setSelectedRepoId] = useState(initialRoute.repoId);
  const [repositories, setRepositories] = useState([]);
  const [loadingRepos, setLoadingRepos] = useState(true);
  const [reposError, setReposError] = useState(null);
  const [pendingQuestion, setPendingQuestion] = useState("");
  const [activeJobInfo, setActiveJobInfo] = useState(null);

  const refreshRepositories = useCallback(async () => {
    try {
      setReposError(null);
      const list = await api.listRepositories();
      setRepositories(list);
      return list;
    } catch (err) {
      setReposError(err.message || "Failed to load repositories.");
      return [];
    } finally {
      setLoadingRepos(false);
    }
  }, []);

  useEffect(() => {
    refreshRepositories();
  }, [refreshRepositories]);

  useEffect(() => {
    const onHashChange = () => {
      const next = parseHashRoute();
      setPage(next.page);
      if (next.repoId !== null) {
        setSelectedRepoId(next.repoId);
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const navigate = useCallback((targetPage, opts = {}) => {
    const repoId = opts.repoId !== undefined ? opts.repoId : null;
    if (opts.question !== undefined) {
      setPendingQuestion(opts.question);
    }
    if (opts.jobInfo !== undefined) {
      setActiveJobInfo(opts.jobInfo);
    }

    let nextHash = "#/";
    if (targetPage === "add") {
      nextHash = "#/add";
    } else if (targetPage === "evaluation") {
      nextHash = "#/evaluation";
    } else if (targetPage === "workspace") {
      nextHash = repoId ? `#/workspace/${encodeURIComponent(repoId)}` : "#/workspace";
    }

    if (window.location.hash !== nextHash) {
      window.location.hash = nextHash;
    }
    setPage(targetPage);
    if (targetPage === "workspace" && opts.repoId !== undefined) {
      setSelectedRepoId(opts.repoId);
    }
  }, []);

  const openWorkspace = useCallback(
    (repoId, question = "") => {
      setSelectedRepoId(repoId);
      navigate("workspace", { repoId, question });
    },
    [navigate]
  );

  const selectedRepo =
    repositories.find((repo) => repo.id === selectedRepoId) || null;

  return (
    <RepoContext.Provider
      value={{
        page,
        navigate,
        openWorkspace,
        repositories,
        loadingRepos,
        reposError,
        refreshRepositories,
        selectedRepoId,
        setSelectedRepoId,
        selectedRepo,
        pendingQuestion,
        setPendingQuestion,
        activeJobInfo,
        setActiveJobInfo,
      }}
    >
      {children}
    </RepoContext.Provider>
  );
}

export function useRepoContext() {
  const ctx = useContext(RepoContext);
  if (!ctx) {
    throw new Error("useRepoContext must be used inside RepoProvider");
  }
  return ctx;
}
