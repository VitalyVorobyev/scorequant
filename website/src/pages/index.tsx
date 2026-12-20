import Link from "@docusaurus/Link";
import Layout from "@theme/Layout";

import {Figure} from "../components/Figure";
import {ReferenceLink} from "../components/ReferenceLink";
import {Tex} from "../components/Tex";
import {WALKTHROUGHS} from "../data/walkthroughs";
import {siteUrl} from "../lib/site";

/**
 * The portal's front page: what the library does and one picture of it, then
 * why score space, what each walkthrough found, and where to start. It quotes
 * no measurement (`tests/test_walkthrough_facts.py` holds it to that) and runs
 * nothing. The two tasks are explained once, on the get-started page.
 */
export default function Home(): React.JSX.Element {
  return (
    <Layout
      title="ScoreQuant"
      description="ScoreQuant sorts events into a few hard bins chosen in score space, so the bins keep as much Fisher information about your parameters as possible."
    >
      <article className="home-article">
        <header>
          <h1>ScoreQuant</h1>
          <p className="home-article__lead">
            A detector records where each photon lands. If you can keep only a few counts,
            which positions should feed the same counter?
          </p>
          <p>
            In a Michelson interferometer, a change in phase moves bright and dark bands across
            the detector. To measure that shift, you also need to account for uncertainty in the
            spacing of the bands.
          </p>
          <p>
            The model gives each position a score describing how sensitive its probability is to
            phase and fringe frequency. ScoreQuant groups similar scores into bins. Each photon
            adds one count to its bin, and you can fit the phase using those counts.
          </p>
          <p className="home-article__install">
            <code>pip install scorequant</code> <Link to="/get-started">Get started →</Link>
          </p>
          <Figure
            src={siteUrl("walkthrough-figures/michelson-d-geometry.png")}
            alt="Three panels. Top left: the raw score plane tinted by six convex cells with straight edges, the trajectory coloured by cell. Top right: the same cells after whitening, an ordinary Voronoi diagram of the cell means. Bottom: the same labels along the detector, a comb of many intervals above six equal segments."
            caption={
              <>
                Follow a colour in the <Link to="/walkthroughs/michelson">Michelson example</Link>.
                A single cell in the score plane (top left) collects photons from several separated
                strips of the detector (bottom). They all feed the same counter.
              </>
            }
            paper
          />
        </header>

        <section aria-labelledby="why">
          <h2 id="why">Why score space</h2>
          <p>
            The score of an observation is the slope of its log likelihood at a reference
            parameter value, <Tex>{String.raw`s(x)=\nabla_\theta \log p(x\mid\theta)`}</Tex>.
            For example, a small phase shift makes photons more likely on one side of a bright
            band and less likely on the other. Counting both sides together can hide the shift.
          </p>
          <p>
            A bin’s score is the mean score of the events it collects. The spread around that
            mean determines how much Fisher information the bin loses. ScoreQuant reports how
            much the counts retain across parameter directions. The D-optimal criterion aims
            to maximize the geometric mean of those retained fractions.
          </p>
        </section>

        <section aria-labelledby="walkthroughs">
          <h2 id="walkthroughs">Walkthroughs</h2>
          <ul className="home-cards">
            {WALKTHROUGHS.map((card) => (
              <li key={card.slug} className="home-card">
                <Link to={card.href} className="home-card__title">
                  {card.title}
                </Link>
                <p>{card.result}</p>
              </li>
            ))}
          </ul>
          <p>
            Working with photon arrival times? The{" "}
            <Link to="/benchmark#fluorescence-lifetime">fluorescence example</Link> shows how
            background light can change which time gates work best.
          </p>
        </section>

        <section aria-labelledby="start">
          <h2 id="start">Get started</h2>
          <p>
            For a single score, try simple thresholds first. With several scores, compare
            against clustering after whitening. Use the same bin budget and fresh events
            for both methods. The <Link to="/benchmark">benchmark</Link> shows when this matters.
          </p>
          <p>
            <Link to="/get-started">Fit and save a rule</Link> for new events. The{" "}
            <ReferenceLink to="guide/">user guide</ReferenceLink> covers inputs, criteria, solvers
            and nuisance parameters. The <Link to="/research">research page</Link> states the
            theorem behind the rule and its limits.
          </p>
        </section>
      </article>
    </Layout>
  );
}
