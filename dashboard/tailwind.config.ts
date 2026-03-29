import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        profit: "#22c55e",
        loss: "#ef4444",
        accent: "#3b82f6",
        warning: "#f59e0b",
        surface: {
          bg: "#0a0a0f",
          card: "#1a1a2e",
          border: "#16213e",
          hover: "#1f1f3a",
        },
      },
      fontFamily: {
        mono: ["JetBrains Mono", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
