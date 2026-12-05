import { useState } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/AppShell";
import { ActorProvider } from "./context/ActorContext";
import { InboxPage } from "./pages/InboxPage";
import { KnowledgePage } from "./pages/KnowledgePage";
import { LeadDetailPage } from "./pages/LeadDetailPage";
import { ReviewPage } from "./pages/ReviewPage";

export function App() {
  const [refreshSignal, setRefreshSignal] = useState(0);
  const bumpRefresh = () => setRefreshSignal((n) => n + 1);

  return (
    <ActorProvider>
      <AppShell refreshSignal={refreshSignal}>
        <Routes>
          <Route
            path="/"
            element={<InboxPage onWorkspaceChanged={bumpRefresh} />}
          />
          <Route
            path="/leads/:leadId"
            element={<LeadDetailPage onWorkspaceChanged={bumpRefresh} />}
          />
          <Route
            path="/review"
            element={<ReviewPage onWorkspaceChanged={bumpRefresh} />}
          />
          <Route path="/knowledge" element={<KnowledgePage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AppShell>
    </ActorProvider>
  );
}

export default App;
