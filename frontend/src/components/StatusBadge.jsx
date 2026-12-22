import React from "react";
import { CheckCircle2, Clock, AlertCircle, Loader2 } from "lucide-react";

const STATUS_STYLES = {
  ready: {
    label: "Ready",
    classes: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    Icon: CheckCircle2,
  },
  completed: {
    label: "Completed",
    classes: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    Icon: CheckCircle2,
  },
  indexing: {
    label: "Indexing",
    classes: "border-blue-500/30 bg-blue-500/10 text-blue-300",
    Icon: Loader2,
    spin: true,
  },
  running: {
    label: "Running",
    classes: "border-blue-500/30 bg-blue-500/10 text-blue-300",
    Icon: Loader2,
    spin: true,
  },
  queued: {
    label: "Queued",
    classes: "border-violet-500/30 bg-violet-500/10 text-violet-300",
    Icon: Clock,
  },
  pending: {
    label: "Pending",
    classes: "border-violet-500/30 bg-violet-500/10 text-violet-300",
    Icon: Clock,
  },
  failed: {
    label: "Failed",
    classes: "border-rose-500/30 bg-rose-500/10 text-rose-300",
    Icon: AlertCircle,
  },
};

export function StatusBadge({ status }) {
  const cfg = STATUS_STYLES[status] || {
    label: status || "Unknown",
    classes: "border-slate-700 bg-slate-800 text-slate-300",
    Icon: Clock,
  };
  const Icon = cfg.Icon;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${cfg.classes}`}
    >
      <Icon className={`h-3.5 w-3.5 ${cfg.spin ? "animate-spin" : ""}`} />
      <span>{cfg.label}</span>
    </span>
  );
}
