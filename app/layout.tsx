import type { Metadata } from "next";
import "./globals.css";
import { Providers } from "@/components/providers";

export const metadata: Metadata = {
  title: "OrgND | Organizational Network Digital-twin",
  description: "Ingest HR data, visualize networks, and simulate change scenarios.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-950 text-slate-100">
        <Providers>
          <div className="max-w-6xl mx-auto px-4 py-6 space-y-6">
            {children}
          </div>
        </Providers>
      </body>
    </html>
  );
}
