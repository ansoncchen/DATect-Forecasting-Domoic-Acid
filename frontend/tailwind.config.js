/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      // Set per theme in index.css: 50 is the window, 900 the text, 500 the faintest text
      colors: {
        white: 'var(--surface)',
        gray: Object.fromEntries([50, 100, 200, 300, 400, 500, 600, 700, 800, 900].map((n) => [n, `var(--gray-${n})`])),
      },
      fontFamily: { sans: ['"Noto Sans"', '"Segoe UI"', 'Tahoma', 'sans-serif'] },
    },
  },
  plugins: [],
}
