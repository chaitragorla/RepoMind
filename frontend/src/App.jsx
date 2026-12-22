import React from "react";
import { RepoProvider, useRepoContext } from "./context/RepoContext";
import { AppLayout } from "./layouts/AppLayout";
import { DashboardPage } from "./pages/DashboardPage";
import { AddRepositoryPage } from "./pages/AddRepositoryPage";
import { WorkspacePage } from "./pages/WorkspacePage";
import { EvaluationPage } from "./pages/EvaluationPage";

function ActivePage() {
  const { page } = useRepoContext();

  if (page === "add") {
    return <AddRepositoryPage />;
  }
  if (page === "workspace") {
    return <WorkspacePage />;
  }
  if (page === "evaluation") {
    return <EvaluationPage />;
  }
  return <DashboardPage />;
}

export default function App() {
  return (
    <RepoProvider>
      <AppLayout>
        <ActivePage />
      </AppLayout>
    </RepoProvider>
  );
}
