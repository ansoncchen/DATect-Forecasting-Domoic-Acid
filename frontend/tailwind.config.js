/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      // The grays of a Qt desktop window: text is black or near it, 500 is the lightest text
      colors: {
        gray: {
          50: '#efefef', 100: '#e6e6e6', 200: '#c7c7c7', 300: '#b8b8b8', 400: '#8c8c8c',
          500: '#555555', 600: '#404040', 700: '#1a1a1a', 800: '#1a1a1a', 900: '#000000',
        },
      },
      fontFamily: { sans: ['"Noto Sans"', '"Segoe UI"', 'Tahoma', 'sans-serif'] },
    },
  },
  plugins: [],
}
