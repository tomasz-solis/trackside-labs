import type { NextConfig } from "next";

const config: NextConfig = {
  output: "export",
  // This folder is the whole app; the repository root holds the Python forecast.
  turbopack: { root: import.meta.dirname },
};

export default config;
