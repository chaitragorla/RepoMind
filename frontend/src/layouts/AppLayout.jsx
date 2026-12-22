import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Code2,
  FolderGit2,
  LayoutDashboard,
  PlusCircle,
} from "lucide-react";
import { useRepoContext } from "../context/RepoContext";
import { api } from "../services/api";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "add", label: "Add Repository", icon: PlusCircle },
  { id: "workspace", label: "Workspace", icon: Code2 },
  { id: "evaluation", label: "Evaluation", icon: BarChart3 },
];

export function AppLayout({ children }) {
  const { page, navigate, selectedRepoId, repositories } = useRepoContext();
  const [health, setHealth] = useState(null);

  useEffect(() => {
    let active = true;
    api
      .getHealth()
      .then((data) => {
        if (active) setHealth(data);
      })
      .catch(() => {
        if (active) setHealth({ status: "offline", gemini_configured: false });
      });
    return () => {
      active = false;
    };
  }, []);

  const handleNavClick = (itemId) => {
    if (itemId === "workspace") {
      const fallbackId =
        selectedRepoId ||
        repositories.find((r) => r.status === "ready")?.id ||
        null;
      navigate("workspace", { repoId: fallbackId });
      return;
    }
    navigate(itemId);
  };

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100 flex flex-col">
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#0b101d]/90 backdrop-blur-md">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => navigate("dashboard")}
            className="flex items-center gap-2.5 text-left group cursor-pointer"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-blue-500/20 to-violet-500/20 border border-blue-500/30 text-blue-400 group-hover:border-blue-400/60 transition-colors">
              <FolderGit2 className="h-5 w-5" />
            </div>
            <div>
              <span className="font-semibold tracking-tight text-slate-100 text-base">
                RepoMind
              </span>
              <span className="hidden sm:inline-block ml-2 rounded-full bg-slate-800/90 px-2 py-0.5 text-[11px] font-medium text-slate-400 border border-slate-700/60">
                Codebase Q&amp;A
              </span>
            </div>
          </button>

          <nav className="flex items-center gap-1 sm:gap-1.5 overflow-x-auto">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = page === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavClick(item.id)}
                  className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors whitespace-nowrap cursor-pointer ${
                    isActive
                      ? "bg-blue-500/15 text-blue-300 border border-blue-500/30"
                      : "text-slate-400 hover:text-slate-100 hover:bg-slate-800/60 border border-transparent"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="hidden md:flex items-center gap-2 text-xs">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 border ${
                health?.status === "ok"
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-rose-500/30 bg-rose-500/10 text-rose-300"
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              {health?.status === "ok" ? "API Online" : "API Offline"}
            </span>
            {health?.status === "ok" && !health?.gemini_configured && (
              <span
                title="Set GEMINI_API_KEY in .env to enable Gemini answers"
                className="rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-amber-300"
              >
                Gemini Key Missing
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="flex-1 mx-auto w-full max-w-7xl px-4 sm:px-6 py-6">
        {children}
      </main>
    </div>
  );
}
