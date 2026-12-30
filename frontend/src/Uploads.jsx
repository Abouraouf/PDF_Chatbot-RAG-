import { useEffect, useRef, useState } from "react";
import { uploadPdf } from "./api.js";

const MAX_BYTES = 10 * 1024 * 1024;

const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function checkFile(file) {
  if (!file.name.toLowerCase().endsWith(".pdf")) throw new Error("Not a PDF file.");
  if (file.size > MAX_BYTES) throw new Error("Larger than the 10 MB limit.");
}

export default function Uploads() {
  const [uploads, setUploads] = useState([]);
  const [dragging, setDragging] = useState(false);
  const picker = useRef(null);
  // Uploads run one at a time: embedding is CPU-heavy on the server.
  const queue = useRef(Promise.resolve());

  function addFiles(files) {
    for (const file of files) {
      const id = crypto.getRandomValues(new Uint32Array(2)).join("-");
      const update = (status, failed = false) =>
        setUploads((all) => all.map((u) => (u.id === id ? { ...u, status, failed } : u)));

      setUploads((all) => [...all, { id, name: file.name, status: "Waiting…", failed: false }]);
      queue.current = queue.current.then(async () => {
        try {
          checkFile(file);
          update("Reading and indexing…");
          const result = await uploadPdf(file);
          update(`Ready: ${count(result.page_count, "page")}, ${count(result.chunk_count, "passage")}`);
        } catch (error) {
          update(error.message, true);
        }
      });
    }
  }

  // Accept drops anywhere so a missed drop doesn't navigate away from the page.
  useEffect(() => {
    const over = (event) => {
      event.preventDefault();
      setDragging(true);
    };
    const leave = (event) => {
      if (!event.relatedTarget) setDragging(false);
    };
    const drop = (event) => {
      event.preventDefault();
      setDragging(false);
      addFiles([...event.dataTransfer.files]);
    };
    window.addEventListener("dragover", over);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragover", over);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("drop", drop);
    };
  }, []);

  return (
    <>
      <section className={dragging ? "drop over" : "drop"} aria-label="Upload PDFs">
        <div>
          <p>Drop PDFs here or choose them</p>
          <p className="hint">Text-based PDFs up to 10 MB. Scanned pages can’t be read.</p>
        </div>
        <button type="button" onClick={() => picker.current.click()}>
          Choose PDFs
        </button>
        <input
          ref={picker}
          type="file"
          accept=".pdf,application/pdf"
          multiple
          hidden
          onChange={(event) => {
            addFiles([...event.target.files]);
            event.target.value = ""; // allow choosing the same file again
          }}
        />
      </section>
      <ul className="uploads" aria-live="polite" aria-label="Uploads">
        {uploads.map((upload) => (
          <li key={upload.id}>
            {upload.name}
            <span className={upload.failed ? "error" : "hint"}>{upload.status}</span>
          </li>
        ))}
      </ul>
    </>
  );
}
