import { notFound } from "next/navigation"
import { ThreadDetail } from "@/components/ThreadDetail"
import { loadDemoThread, loadDemoThreads } from "@/lib/workflow/demo-data"

type ThreadPageProps = {
  readonly params: Promise<{ readonly id: string }>
}

export async function generateStaticParams() {
  const threads = await loadDemoThreads()
  return threads.map((item) => ({ id: item.run.fixtureId }))
}

export default async function ThreadPage({ params }: ThreadPageProps) {
  const { id } = await params
  const item = await loadDemoThread(id)
  if (item === null) return notFound()
  return (
    <main>
      <ThreadDetail item={item} />
    </main>
  )
}
