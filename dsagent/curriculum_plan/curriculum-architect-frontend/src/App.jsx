import { useState } from "react";

const BACKEND_URL = "http://localhost:8000/api/build_plan";

export default function App() {
  const [userDescription, setUserDescription] = useState("");
  const [mode, setMode] = useState("full"); // "brief" or "full" – for now only controls display
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [showRawJson, setShowRawJson] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setIsLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(BACKEND_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_description: userDescription,
          // backend always returns full plan; we just choose what to show
          weeks_to_expand: [1],
        }),
      });

      if (!response.ok) {
        throw new Error(`Backend error: ${response.status}`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      console.error(err);
      setError(err.message || "Something went wrong");
    } finally {
      setIsLoading(false);
    }
  };

  const brief = result?.brief;
  const curriculum = result?.curriculum;
  const week1 = result?.weeks?.["1"] || result?.weeks?.[1];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <div className="mx-auto max-w-6xl px-4 py-10 md:py-12">
        {/* Header */}
        <header className="mb-8">
          <h1 className="text-3xl md:text-4xl font-bold tracking-tight">
            Curriculum Architect
          </h1>
          <p className="mt-2 max-w-2xl text-sm md:text-base text-slate-600">
            Describe your role, goals, and time. I’ll design an AI learning path
            for you, powered by your local Mixtral-based pipeline.
          </p>
        </header>

        {/* Main content: input + output */}
        <div className="grid gap-6 md:grid-cols-[minmax(0,1.1fr)_minmax(0,1.4fr)] items-start">
          {/* Left: Input card */}
          <section className="rounded-2xl bg-white shadow-sm border border-slate-200 p-4 md:p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-semibold text-slate-800">Your context</h2>
              <div className="inline-flex rounded-full bg-slate-100 p-0.5">
                <button
                  type="button"
                  onClick={() => setMode("brief")}
                  className={`px-3 py-1 text-xs md:text-sm rounded-full transition ${
                    mode === "brief"
                      ? "bg-white shadow-sm text-slate-900"
                      : "text-slate-500"
                  }`}
                >
                  Brief only
                </button>
                <button
                  type="button"
                  onClick={() => setMode("full")}
                  className={`px-3 py-1 text-xs md:text-sm rounded-full transition ${
                    mode === "full"
                      ? "bg-white shadow-sm text-slate-900"
                      : "text-slate-500"
                  }`}
                >
                  Brief + Curriculum
                </button>
              </div>
            </div>

            <form onSubmit={handleSubmit} className="space-y-3">
              <label className="block text-xs font-medium text-slate-600">
                Describe your role, tools, goal, and time (e.g. “Data analyst,
                SQL + Tableau, want to use AI to speed up analysis, 5 weeks, 4
                hours/week.”)
              </label>
              <textarea
                value={userDescription}
                onChange={(e) => setUserDescription(e.target.value)}
                rows={6}
                className="w-full rounded-xl border border-slate-300 bg-slate-50/70 px-3 py-2 text-sm outline-none focus:border-sky-500 focus:ring-2 focus:ring-sky-100 resize-none"
                placeholder="I’m a data analyst working mostly in SQL and Tableau..."
              />

              {error && (
                <div className="text-sm text-red-600 bg-red-50 border border-red-100 rounded-xl px-3 py-2">
                  {error}
                </div>
              )}

              <div className="flex items-center justify-between pt-2">
                <div className="text-xs text-slate-500">
                  Using local model: <span className="font-medium">Mixtral-8x7B</span>
                </div>
                <button
                  type="submit"
                  disabled={isLoading || !userDescription.trim()}
                  className="inline-flex items-center gap-2 rounded-full bg-sky-600 px-4 py-2 text-sm font-semibold text-white shadow-sm hover:bg-sky-700 disabled:bg-slate-300 disabled:cursor-not-allowed transition"
                >
                  {isLoading ? (
                    <>
                      <span className="h-3 w-3 rounded-full border-2 border-white border-t-transparent animate-spin" />
                      Generating…
                    </>
                  ) : (
                    "Generate plan"
                  )}
                </button>
              </div>
            </form>
          </section>

          {/* Right: Output */}
          <section className="space-y-4">
            {!result && !isLoading && (
              <div className="rounded-2xl border border-dashed border-slate-300 bg-white/60 p-4 md:p-6 text-sm text-slate-500">
                Output will appear here. Paste your context on the left and hit{" "}
                <span className="font-semibold">Generate plan</span>.
              </div>
            )}

            {result && (
              <>
                {/* Brief card */}
                {brief && (
                  <div className="rounded-2xl border bg-white/90 shadow-sm p-4 md:p-5 space-y-2">
                    <h2 className="text-sm font-semibold text-slate-800">
                      Learner brief
                    </h2>
                    <p className="text-xs uppercase tracking-wide text-slate-400">
                      {brief.role}
                    </p>
                    <p className="text-sm text-slate-700">
                      <span className="font-medium">Context:</span>{" "}
                      {brief.context}
                    </p>
                    <p className="text-sm text-slate-700">
                      <span className="font-medium">Goal:</span> {brief.goal}
                    </p>
                    <p className="text-sm text-slate-700">
                      <span className="font-medium">Timeline:</span>{" "}
                      {brief.timeline_weeks} weeks ·{" "}
                      {brief.hours_per_week} hrs/week
                    </p>
                    <p className="text-sm text-slate-700">
                      <span className="font-medium">Final deliverable:</span>{" "}
                      {brief.final_deliverable}
                    </p>
                  </div>
                )}

                {/* Curriculum summary (hide when "brief only") */}
                {mode === "full" && curriculum && (
                  <div className="rounded-2xl border bg-white/90 shadow-sm p-4 md:p-5 space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <h2 className="text-sm font-semibold text-slate-800">
                        Curriculum overview
                      </h2>
                      <span className="rounded-full bg-slate-100 px-3 py-1 text-[11px] font-medium text-slate-600">
                        {curriculum.timeline_weeks} weeks ·{" "}
                        {curriculum.hours_per_week} hrs/week
                      </span>
                    </div>

                    <p className="text-sm text-slate-700">
                      {curriculum.profile_summary}
                    </p>

                    <div className="space-y-2">
                      {curriculum.weeks?.map((w) => (
                        <div
                          key={w.week_number}
                          className="rounded-xl border border-slate-200 bg-slate-50/80 px-3 py-2"
                        >
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-semibold text-slate-800">
                              Week {w.week_number}: {w.title}
                            </span>
                          </div>
                          <ul className="mt-1 space-y-0.5 text-xs text-slate-600">
                            {w.objectives?.slice(0, 2).map((obj, i) => (
                              <li key={i}>• {obj}</li>
                            ))}
                          </ul>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Week 1 detail, if available */}
                {mode === "full" && week1 && (
                  <div className="rounded-2xl border bg-white/95 shadow-sm p-4 md:p-5 space-y-3">
                    <h2 className="text-sm font-semibold text-slate-800">
                      Week {week1.week_number} – Session breakdown
                    </h2>
                    <div className="space-y-3 max-h-64 overflow-y-auto pr-1">
                      {week1.sessions?.map((s) => (
                        <div
                          key={s.session_number}
                          className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2"
                        >
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-semibold text-slate-800">
                              Session {s.session_number}: {s.title}
                            </span>
                            <span className="text-[11px] text-slate-500">
                              {s.duration_minutes} min
                            </span>
                          </div>
                          <ul className="mt-1 text-xs text-slate-600 space-y-0.5">
                            {s.objectives?.map((o, i) => (
                              <li key={i}>• {o}</li>
                            ))}
                          </ul>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Raw JSON toggle */}
                <div className="pt-1">
                  <button
                    type="button"
                    onClick={() => setShowRawJson((v) => !v)}
                    className="text-xs text-slate-500 hover:text-slate-700 underline underline-offset-2"
                  >
                    {showRawJson ? "Hide raw JSON" : "Show raw JSON"}
                  </button>

                  {showRawJson && (
                    <pre className="mt-2 max-h-64 overflow-auto rounded-xl bg-slate-900 text-[11px] text-slate-50 p-3">
                      {JSON.stringify(result, null, 2)}
                    </pre>
                  )}
                </div>
              </>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
