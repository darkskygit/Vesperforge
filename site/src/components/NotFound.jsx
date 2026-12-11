import { BrandLink } from "./Brand.jsx";

export function NotFound() {
  return (
    <>
      <header className="topbar">
        <div className="wrap topbar-in"><BrandLink /></div>
      </header>
      <main className="lost">
        <div className="panel lost-card">
          <div className="lost-body">
            <p className="eyebrow"><span className="eyebrow-num">404</span>Not found</p>
            <h1 className="headline">Nothing here.</h1>
            <p className="body">There is no page at this address.</p>
          </div>
          <div className="lost-foot">
            <a href="/" className="btn btn-primary btn-sm">Go to vesperforge.dev</a>
            <a href="https://github.com/darkskygit/Vesperforge" className="text-link">GitHub</a>
          </div>
        </div>
      </main>
    </>
  );
}
