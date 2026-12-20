import clsx from "clsx";
import {useState} from "react";

export interface FigureProps {
  alt: string;
  caption: React.ReactNode;
  /** Mat a light-background image on a permanently white card, see `.chart-figure--paper`. */
  paper?: boolean;
  src: string;
  wide?: boolean;
}

/**
 * A captioned static image, sharing the `.chart-figure` frame the SVG charts
 * already use so a page mixes generated plots and rendered images without a
 * visible seam.
 *
 * `src` is a site-rooted URL, so callers pass it through `siteUrl()`; the file
 * itself belongs in `website/static/figures/`, which is committed, and never in
 * `website/static/walkthrough-figures/`, which is generated and gitignored.
 */
export function Figure({alt, caption, paper = false, src, wide = false}: FigureProps): React.JSX.Element {
  const [zoom, setZoom] = useState(false);
  return (
    <figure
      className={clsx("chart-figure", wide && "chart-figure--wide", paper && "chart-figure--paper")}
    >
      {paper && (
        <button type="button" className="chart-zoom" onClick={() => setZoom(!zoom)}>
          {zoom ? "Fit to page" : "Enlarge figure"}
        </button>
      )}
      <div className={zoom ? "chart-scroll" : undefined} tabIndex={zoom ? 0 : undefined}
        role={zoom ? "group" : undefined} aria-label={zoom ? "Enlarged figure, scroll to explore" : undefined}>
        <img alt={alt} src={src} />
      </div>
      <figcaption>{caption}</figcaption>
    </figure>
  );
}
