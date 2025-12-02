import { useState } from "react";

export default function App() {
  const [query, setQuery] = useState("");
  const [response, setResponse] = useState(null);
  const [loading, setLoading] = useState(false);

  async function sendQuery() {
    if (!query.trim()) return;
    setLoading(true);

    try {
      const res = await fetch("http://127.0.0.1:8000/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          chat_history: [],
        }),
      });

      const data = await res.json();
      setResponse(data.answer);
    } catch (err) {
      setResponse("❌ Error: Could not reach backend.");
    }

    setLoading(false);
  }

  return (
    <div className="min-h-screen bg-slate-900 text-white flex flex-col items-center pt-20 px-5">
      <h1 className="text-2xl font-semibold mb-6">
        🇮🇳 India-AQGPT — Delhi Air Quality Assistant
      </h1>

      <textarea
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="Ask about PM2.5, AQI trends, rainfall correlation..."
        className="w-full max-w-2xl h-32 p-4 rounded-lg text-black"
      />

      <button
        onClick={sendQuery}
        disabled={loading}
        className="mt-4 px-6 py-3 bg-green-500 hover:bg-green-600 rounded-lg text-lg disabled:bg-gray-500"
      >
        {loading ? "Thinking..." : "Submit"}
      </button>

      {response && (
        <div className="mt-8 w-full max-w-2xl p-4 bg-slate-800 rounded-lg border border-gray-600 whitespace-pre-wrap">
          {response}
        </div>
      )}
    </div>
  );
}

