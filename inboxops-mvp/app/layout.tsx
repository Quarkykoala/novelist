import type { Metadata } from "next"
import type { ReactNode } from "react"
import "./globals.css"

export const metadata: Metadata = {
  title: "InboxOps Fixture MVP",
  description: "AI coordinator for shared sales/customer inboxes using synthetic fixtures only.",
}

export default function RootLayout({ children }: Readonly<{ readonly children: ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  )
}
