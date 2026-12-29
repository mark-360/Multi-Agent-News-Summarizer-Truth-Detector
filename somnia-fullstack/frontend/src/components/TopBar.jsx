import React, { useEffect, useState } from "react";

function formatClock(date) {
  return date.toLocaleTimeString("en-US", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: true,
  });
}

export default function TopBar() {
  const [clock, setClock] = useState(() => formatClock(new Date()));

  useEffect(() => {
    const timer = setInterval(() => setClock(formatClock(new Date())), 1000);
    return () => clearInterval(timer);
  }, []);

  return (
    <header className="topbar">
      <div className="topbar-marquee">
        ★ Welcome to SOMNIA · Fast News &amp; Truth Check ★
      </div>
      <div className="topbar-clock" aria-label="Local time">
        {clock}
      </div>
    </header>
  );
}
