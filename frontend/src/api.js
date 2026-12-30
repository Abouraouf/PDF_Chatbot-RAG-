async function post(url, options) {
  let response;
  try {
    response = await fetch(url, { method: "POST", ...options });
  } catch {
    throw new Error("Could not reach the app. Check that it is running.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok || !body) {
    // FastAPI validation errors return a list instead of a string.
    const detail = Array.isArray(body?.detail) ? body.detail[0]?.msg : body?.detail;
    throw new Error(detail || `Request failed (${response.status}).`);
  }
  return body;
}

export function uploadPdf(file) {
  const data = new FormData();
  data.append("file", file);
  return post("/upload", { body: data });
}

export function askQuestion(question) {
  return post("/ask", {
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
}
