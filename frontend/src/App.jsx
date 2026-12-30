import Chat from "./Chat.jsx";
import Uploads from "./Uploads.jsx";

export default function App() {
  return (
    <>
      <header>
        <h1>Ask your PDFs</h1>
        <p>Upload a PDF, then ask about it. Everything runs on this machine.</p>
      </header>
      <Chat>
        <Uploads />
      </Chat>
    </>
  );
}
