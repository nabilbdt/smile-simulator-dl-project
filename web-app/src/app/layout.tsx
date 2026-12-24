import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SIMLEY — AI Smile Simulator",
  description:
    "Clinical calm with landmark-constrained deep learning previews for Whitening, Clear Aligners, and Porcelain Veneers.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <head>
        {/* Switzer (400, 500, 600, 700) from Fontshare + Geist Mono (500) from Google Fonts */}
        <link rel="preconnect" href="https://api.fontshare.com" crossOrigin="anonymous" />
        <link
          href="https://api.fontshare.com/v2/css?f[]=switzer@400,500,600,700&display=swap"
          rel="stylesheet"
        />
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Geist+Mono:wght@500&display=swap"
          rel="stylesheet"
        />
      </head>
      <body suppressHydrationWarning className="min-h-screen bg-[#EDF1F6] text-[#0A1020]">{children}</body>
    </html>
  );
}
