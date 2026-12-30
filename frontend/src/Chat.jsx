import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { askQuestion } from "./api.js";

function Sources({ sources }) {
  if (!sources.length) return null;
  return (
    <details>
      <summary>Sources ({sources.length})</summary>
      {sources.map((source) => (
        <article className="source" key={source.chunk_id}>
          <h3>{source.filename}</h3>
          <span className="hint">
            Passage {source.chunk_id}, distance {source.cosine_distance.toFixed(3)} (lower is closer)
          </span>
          <p tabIndex={0}>{source.content}</p>
        </article>
      ))}
    </details>
  );
}

function Turn({ turn }) {
  const ref = useRef(null);
  // Show a new question at once, then its answer when it arrives.
  useEffect(() => {
    ref.current.scrollIntoView({ block: turn.status === "pending" ? "end" : "nearest" });
  }, [turn.status]);

  return (
    <article className="turn" ref={ref}>
      <p className="question">{turn.question}</p>
      <p className={`answer ${turn.status}`}>{turn.answer}</p>
      <Sources sources={turn.sources} />
    </article>
  );
}

export default function Chat({ children }) {
  const [turns, setTurns] = useState([]);
  const [draft, setDraft] = useState("");
  const input = useRef(null);
  const busy = turns.at(-1)?.status === "pending";

  // Grow the box with its text.
  useLayoutEffect(() => {
    input.current.style.height = "auto";
    input.current.style.height = `${input.current.scrollHeight + 2}px`;
  }, [draft]);

  async function submit(event) {
    event.preventDefault();
    const question = draft.trim();
    if (!question || busy) return;

    const finish = (changes) =>
      setTurns((all) => [...all.slice(0, -1), { ...all.at(-1), ...changes }]);

    setTurns((all) => [
      ...all,
      {
        id: all.length,
        question,
        status: "pending",
        answer: "Searching your PDFs and writing an answer…",
        sources: [],
      },
    ]);
    setDraft("");
    try {
      const result = await askQuestion(question);
      finish({ status: "done", answer: result.answer, sources: result.sources });
    } catch (error) {
      finish({ status: "error", answer: error.message });
      setDraft((current) => current || question); // keep it for a retry
    }
    input.current?.focus({ preventScroll: true });
  }

  return (
    <>
      <main>
        {children}
        <section aria-live="polite" aria-label="Conversation">
          {turns.length === 0 && (
            <p className="empty">
              Your answers will appear here with the passages they came from. Each question
              searches every PDF uploaded so far and is answered on its own, without memory of
              earlier questions.
            </p>
          )}
          {turns.map((turn) => (
            <Turn key={turn.id} turn={turn} />
          ))}
        </section>
      </main>
      <footer>
        <form onSubmit={submit}>
          <textarea
            ref={input}
            rows={1}
            maxLength={2000}
            required
            aria-label="Question"
            placeholder="Ask a question about your PDFs"
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                event.currentTarget.form.requestSubmit();
              }
            }}
          />
          <button className="primary" type="submit" disabled={busy}>
            Ask
          </button>
        </form>
      </footer>
    </>
  );
}
