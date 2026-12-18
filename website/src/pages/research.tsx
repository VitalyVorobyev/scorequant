import Link from "@docusaurus/Link";
import useBrokenLinks from "@docusaurus/useBrokenLinks";
import Layout from "@theme/Layout";

import {Figure} from "../components/Figure";
import {ReferenceLink} from "../components/ReferenceLink";
import {Tex} from "../components/Tex";
import {siteUrl} from "../lib/site";

const REPOSITORY = "https://github.com/VitalyVorobyev/scorequant/tree/main";

export default function Research(): React.JSX.Element {
  // Plain TSX headings need explicit registration for links from MDX.
  useBrokenLinks().collectAnchor("evaluation");
  return (
    <Layout
      title="Research"
      description="When fitted labels give a rule for new events and how to measure the information it retains."
    >
      <article className="home-article">
        <header>
          <h1>Research</h1>
          <p className="home-article__lead">
            You have assigned every simulated photon to a counter. Where should the next
            photon go? A theorem tells us when the fitted labels determine a nearest-centre
            rule. A separate question is how much information it keeps on a new exposure.
          </p>
        </header>

        <section aria-labelledby="theorem">
          <h2 id="theorem">When labels give a rule</h2>
          <p>
            Start with a finite table of distinct scores after merging duplicates and setting
            aside zero-weight rows. Every bin must have positive mass. Write <Tex>I</Tex> for
            the information retained by the bins and assume it is nonsingular.
          </p>
          <p>
            For ordinary D-optimality, a partition is exchange-stable if no admissible move
            of a single score to another bin increases <Tex>{String.raw`\log\det I`}</Tex>.
            In exact arithmetic every score in such a partition lies strictly closer to its
            own bin mean than to any other in the metric <Tex>{String.raw`I^{-1}`}</Tex>.
          </p>
          <p>
            This gives a prediction rule. Compute the new photon’s score and choose the
            nearest mean in that metric. The rule reproduces the original positive-weight
            labels. Stability alone leaves open whether a different grouping could do better.
          </p>
          <Figure
            src={siteUrl("walkthrough-figures/michelson-d-geometry.png")}
            alt="Three panels. Top left: the raw score plane tinted by six convex cells with straight edges, the trajectory coloured by cell. Top right: the same cells after whitening, an ordinary Voronoi diagram of the cell means. Bottom: the same labels along the detector, a comb of many intervals above six equal segments."
            caption="A stable partition from the Michelson walkthrough. After whitening by the binned information (right), its cells are an ordinary Voronoi diagram of the cell means."
            paper
          />
        </section>

        <section aria-labelledby="limits">
          <h2 id="limits">Where the guarantee stops</h2>
          <p>
            <strong>Numerical compilation.</strong> A scan limit can leave improving moves.
            Check <code>exchange_stable</code> before calling{" "}
            <ReferenceLink to="guide/#the-one-crossing-compiling-a-partition">compile_quantizer</ReferenceLink>.
            At positive tolerance the compiler checks disagreements individually. Their combined
            effect can still destroy a direction of information.
          </p>
          <p>
            <strong>Changing labels.</strong> A nearest-centre partition can still admit an
            improving move. Moving every event to its current nearest centre at once can
            even reduce the determinant. The <Link to="/ideas/lloyd">Lloyd example</Link>{" "}
            shows why the solver checks a proposed batch.
          </p>
          <p>
            <strong>Fitting nuisance parameters.</strong> Suppose the fringe spacing is uncertain
            and only the phase matters. With this profiled objective, even the best partition
            can require a nonconvex cell. The{" "}
            <Link to="/ideas/nuisance">triangle example</Link> shows why a reusable profiled rule
            needs a separate fit.
          </p>
        </section>

        <section aria-labelledby="evaluation">
          <h2 id="evaluation">What will a new exposure retain?</h2>
          <p>
            Freeze the score map and the rule before collecting independent hits from the
            reference distribution. With true scores,{" "}
            <ReferenceLink to="api/#held-out-retention-uncertainty">retention_uncertainty</ReferenceLink>{" "}
            estimates sampling error for ordinary D-retention under large-sample assumptions.
            Rare bins can make the interval unreliable.
          </p>
          <p>
            The <a href={`${REPOSITORY}/research/paper#what-can-an-independent-sample-certify`}>coverage study</a>{" "}
            compares finite-sample bounds for bounded scores. One approach measures how much
            scores can vary inside a bin. It can give tighter intervals when those limits
            and the score units are fixed in advance. Rare directions can still leave almost
            the entire range possible.
          </p>
          <p>
            These bounds concern the score you supplied. A classifier can give inaccurate
            scores even when its density ratios average to the expected value. The{" "}
            <Link to="/ideas/retention">retention essay</Link> separates that error from
            uncertainty due to the size of the sample.
          </p>
        </section>

        <section aria-labelledby="record">
          <h2 id="record">Proofs and counterexamples</h2>
          <p>
            The exact finite theorem has a Lean proof in{" "}
            <a href={`${REPOSITORY}/research/formal`}>research/formal</a>. It builds on the
            single-parameter theory of score thresholds and classical determinant updates
            for moving a point between clusters. The proof covers vector scores and checks
            the mathematics. The Python implementation has separate numerical tests.
          </p>
          <p>
            The <a href={`${REPOSITORY}/research/paper`}>draft manuscript</a> gives the arguments
            for simultaneous reassignment, nuisance parameters, estimated scores and independent
            evaluation. These extensions await independent review. Exact examples are in{" "}
            <a href={`${REPOSITORY}/tests/fixtures/counterexamples`}>tests/fixtures/counterexamples</a>.
          </p>
        </section>
      </article>
    </Layout>
  );
}
