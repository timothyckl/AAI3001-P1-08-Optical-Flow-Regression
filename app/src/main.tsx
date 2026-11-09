import { createRoot } from "react-dom/client"
import "@fontsource-variable/geist"

import { App } from "./app"
import "./index.css"

createRoot(document.getElementById("root")!).render(<App />)
