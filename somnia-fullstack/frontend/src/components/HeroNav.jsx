import React from "react";
import { NavLink, useLocation } from "react-router-dom";

const NAV_TABS = [
  { to: "/", label: "Feed", end: true },
  { to: "/summary", label: "Summary" },
  { to: "/truth-check", label: "Truth Check" },
  { to: "/sources", label: "Sources" },
  { to: "/fishing", label: "Go Fishing" },
  { to: "/mlops", label: "MLOps" },
];

export default function HeroNav() {
  const location = useLocation();
  const onStoryRoute = location.pathname.startsWith("/story/");
  const onCheckRoute = location.pathname.startsWith("/check/");

  return (
    <>
      <div className="hero-banner">
        <div className="hero-brand">
          <h1 className="hero-wordmark">SOMNIA</h1>
          <p className="hero-subtitle">FAST NEWS &amp; TRUTH CHECK</p>
        </div>
      </div>
      <nav className="nav-strip" aria-label="Main navigation">
        {NAV_TABS.map((tab) => (
          <NavLink
            key={tab.to}
            to={tab.to}
            end={tab.end}
            className={({ isActive }) => {
              const active =
                isActive ||
                (tab.to === "/" && onStoryRoute) ||
                (tab.to === "/truth-check" && onCheckRoute);
              return `nav-pill${active ? " active" : ""}`;
            }}
          >
            {tab.label}
          </NavLink>
        ))}
      </nav>
    </>
  );
}
