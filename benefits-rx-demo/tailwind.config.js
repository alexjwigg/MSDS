/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        brand: {
          50: '#eefbf6',
          100: '#d6f5e8',
          200: '#b0ead4',
          300: '#7bd9ba',
          400: '#43c09b',
          500: '#1ea582',
          600: '#11856a',
          700: '#0f6a57',
          800: '#105446',
          900: '#0f463b',
        },
        ink: {
          900: '#0b1f2a',
          700: '#1f3a47',
          500: '#48646f',
        },
      },
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', 'sans-serif'],
      },
      boxShadow: {
        card: '0 1px 2px rgba(11,31,42,0.06), 0 8px 24px rgba(11,31,42,0.06)',
      },
      keyframes: {
        countup: {
          from: { opacity: '0', transform: 'translateY(6px)' },
          to: { opacity: '1', transform: 'translateY(0)' },
        },
        fadeup: {
          from: { opacity: '0', transform: 'translateY(10px)' },
          to: { opacity: '1', transform: 'translateY(0)' },
        },
      },
      animation: {
        countup: 'countup 0.5s ease-out',
        fadeup: 'fadeup 0.5s ease-out both',
      },
    },
  },
  plugins: [],
};
