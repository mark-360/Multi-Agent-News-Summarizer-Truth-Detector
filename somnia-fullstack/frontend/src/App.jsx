import React, { Suspense, lazy } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import TopBar from "./components/TopBar";
import HeroNav from "./components/HeroNav";
import FeedPage from "./pages/FeedPage";
import SummaryPage from "./pages/SummaryPage";
import TruthCheckPage from "./pages/TruthCheckPage";
import EvidenceRoomPage from "./pages/EvidenceRoomPage";
import SourcesPage from "./pages/SourcesPage";
import MlopsPage from "./pages/MlopsPage";

const FishingPage = lazy(() => import("./pages/FishingPage"));

export default function App() {
  return (
    <div className="somnia-outer">
      <div className="somnia-shell">
        <TopBar />
        <HeroNav />
        <main className="page-body">
          <Routes>
            <Route path="/" element={<FeedPage />} />
            <Route path="/summary" element={<SummaryPage />} />
            <Route path="/truth-check" element={<TruthCheckPage />} />
            <Route path="/story/:id" element={<EvidenceRoomPage mode="story" />} />
            <Route path="/check/:id" element={<EvidenceRoomPage mode="check" />} />
            <Route path="/sources" element={<SourcesPage />} />
            <Route path="/mlops" element={<MlopsPage />} />
            <Route
              path="/fishing"
              element={
                <Suspense
                  fallback={
                    <p className="muted-note">Heading down to the lakeside dock...</p>
                  }
                >
                  <FishingPage />
                </Suspense>
              }
            />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
      </div>
    </div>
  );
}
