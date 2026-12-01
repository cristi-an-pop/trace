import React from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { MotionConfig } from "motion/react";
import { ThemeProvider } from "@/lib/theme";
import { WorkspaceShell } from "@/lib/workspace";
import ChatPage from "@/pages/ChatPage";
import PatientRecordPage from "@/pages/PatientRecordPage";
import BenchmarksPage from "@/pages/BenchmarksPage";

export default function App() {
  return (
    <MotionConfig reducedMotion="user">
      <ThemeProvider>
        <BrowserRouter>
          <WorkspaceShell>
            <Routes>
              <Route path="/" element={<ChatPage />} />
              <Route path="/record/:id" element={<PatientRecordPage />} />
              <Route path="/benchmarks" element={<BenchmarksPage />} />
            </Routes>
          </WorkspaceShell>
        </BrowserRouter>
      </ThemeProvider>
    </MotionConfig>
  );
}
