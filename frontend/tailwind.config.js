/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        abyss: { 950: "#020a12", 900: "#05131f", 850: "#081a29", 800: "#0b2133", 700: "#12304a", 600: "#1b4566" },
        sonar: { 400: "#4fd1c5", 500: "#2bb7aa" },
        warn: "#f2a600", danger: "#ec4647",
      },
      fontFamily: { mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"] },
    },
  },
  plugins: [],
};
