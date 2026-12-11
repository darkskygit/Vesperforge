import { hydrateRoot } from "react-dom/client";
import { App } from "./App.jsx";
import "./site.css";

hydrateRoot(document.getElementById("app"), <App />);
