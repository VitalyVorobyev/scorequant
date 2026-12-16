import {factsFor} from "../lib/facts";

/**
 * The walkthrough index: one card per applied problem.
 *
 * A card states the problem first, then the data, and only then the parts of
 * the library the page uses, as tags a reader can match against their own
 * situation. The task tag is always present, because whether a page labels a
 * fixed table or fits a reusable rule is the first thing to know about it. Bin
 * budgets come from the walkthrough facts, never from a literal typed here.
 */

export type TagKind = "task" | "input" | "criterion" | "solver";

export interface WalkthroughTag {
  kind: TagKind;
  label: string;
}

export interface WalkthroughCard {
  slug: string;
  title: string;
  /** Route within the portal. */
  href: string;
  /** The question the page answers, in one sentence; shown first. */
  lead: string;
  /** What is measured and what is to be estimated, and what the page finds. */
  problem: string;
  /** Where the data comes from and what kind of evidence it is. */
  data: string;
  /** What the page finds, in one line; the front page shows it under the title. */
  result: string;
  tags: readonly WalkthroughTag[];
}

export const TAG_KIND_LABELS: Record<TagKind, string> = {
  task: "Task",
  input: "Input",
  criterion: "Criterion",
  solver: "Solver"
};

const michelson = factsFor("michelson");
const ratios = factsFor("ratios");
const flowcyt = factsFor("flowcyt");
const hep = factsFor("hep");

export const WALKTHROUGHS: readonly WalkthroughCard[] = [
  {
    slug: "michelson",
    title: "Phase Estimation in a Michelson Interferometer",
    href: "/walkthroughs/michelson",
    lead:
      `Which detector positions should ${michelson("bins")} counters collect from, so the fringe ` +
      "phase survives while its frequency floats?",
    problem:
      "A fringe pattern is read out by a detector with a fixed number of counters, and the " +
      "fringe phase is to be estimated while the fringe frequency floats beside it. The page " +
      `asks which detector positions each of ${michelson("bins")} counters should collect from, ` +
      "and shows why equal segments can lose the phase entirely.",
    data:
      "An idealised photon-arrival model with a closed-form score, integrated by deterministic " +
      "quadrature. No recorded instrument data.",
    result:
      "Equal detector segments can lose the phase entirely; cells drawn in score space keep it, " +
      "and the D-optimal cells compile into a reusable rule.",
    tags: [
      {kind: "task", label: "optimize_partition"},
      {kind: "task", label: "fit_quantizer"},
      {kind: "input", label: "ScoreFunction"},
      {kind: "input", label: "IntegrationSource"},
      {kind: "criterion", label: "ProfiledDOptimality"},
      {kind: "criterion", label: "DOptimality"},
      {kind: "solver", label: "DExchangeConfig"},
      {kind: "solver", label: "SoftVoronoiConfig"}
    ]
  },
  {
    slug: "ratios",
    title: "From a classifier to Fisher-preserving bins",
    href: "/walkthroughs/ratios",
    lead:
      "Can a calibrated classifier stand in for the likelihood, and is the retention it reports " +
      "about the data or about the classifier?",
    problem:
      "A two-component mixture whose signal fraction is to be estimated, with the component " +
      "densities standing in for a likelihood nobody has. A classifier's calibrated posteriors, " +
      "divided by its training proportions, estimate the density ratio the score depends on. The " +
      `page fits ${ratios("bins")} bins on that estimate and asks whether the retention the ` +
      "library reports is about the data or about the classifier.",
    data:
      "A synthetic mixture of two normal densities, generated so that the exact score is also " +
      "known and the estimate can be checked against it.",
    result:
      "A calibrated classifier can stand in for the likelihood, but the retention ScoreQuant " +
      "then reports describes the classifier's estimate, not the data.",
    tags: [
      {kind: "task", label: "fit_quantizer"},
      {kind: "input", label: "ratios.DensityRatioScore"},
      {kind: "criterion", label: "DOptimality"},
      {kind: "solver", label: "DExchangeConfig"}
    ]
  },
  {
    slug: "hep",
    title: "A Higgs boson measurement",
    href: "/walkthroughs/hep",
    lead: `Can ${hep("bins")} counts distinguish an increase in Higgs decays from a shift in detector calibration?`,
    problem:
      "A shift in the measured energy can make background collisions look more like signal. " +
      "Events that look equally promising to a classifier can respond quite differently to that shift.",
    data: "Simulated collisions from the FAIR Universe HiggsML dataset, reconstructed at several energy scales.",
    result:
      "When the fit must also determine the energy calibration, grouping collisions by their " +
      "response to calibration gives a more precise signal rate than slicing the classifier output.",
    tags: [
      {kind: "task", label: "fit_quantizer"},
      {kind: "input", label: "ScoreSample"},
      {kind: "criterion", label: "ProfiledDOptimality"},
      {kind: "criterion", label: "DOptimality"},
      {kind: "solver", label: "SoftVoronoiConfig"}
    ]
  },
  {
    slug: "flowcyt",
    title: "Bone-marrow cell populations",
    href: "/walkthroughs/flowcyt",
    lead: `How accurately can ${flowcyt("bins")} counts describe the composition of a bone-marrow sample?`,
    problem:
      "Mast cells are a minority in every bin. To estimate their abundance, we measure how " +
      "each population spreads across the bins in labelled reference samples.",
    data: "Bone-marrow samples from the FlowCyt benchmark, with whole patients set aside for testing.",
    result:
      `On the patients set aside for testing, ${flowcyt("bins")} counts gave nearly the same average ` +
      "error in population fractions as the individual classifier readings.",
    tags: [
      {kind: "task", label: "fit_quantizer"},
      {kind: "input", label: "ScoreSample"},
      {kind: "criterion", label: "DOptimality"},
      {kind: "solver", label: "SoftVoronoiConfig"}
    ]
  }
];
