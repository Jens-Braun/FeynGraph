$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

light = {"u", "u~", "c", "c~", "d", "d~", "s", "s~", "b", "b~"};

amp = FGFCAmplitude[
  {"t", "g"} -> {"t"},
  1,
  $FeynGraphModel,
  OPIComponents -> 1,
  Tadpoles -> 0,
  CouplingPowers -> {"QED" -> 0},
  PropagatorCounts -> Thread[light -> 0]
] /. {
  Parameter["G"] -> -SMP["g_s"],
  Parameter["MT"] -> SMP["m_t"]
} // ChangeDimension[#, D] &;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[1, 2 -> 1, ExcludeTopologies -> {Tadpoles, WFCorrections}],
      {F[3, {3}], V[5]} -> {F[3, {3}]},
      InsertionLevel -> {Particles},
      Model -> "SMQCD",
      ExcludeParticles -> {S[_], V[1 | 2 | 3], U[1 | 2 | 3 | 4], F[3 | 4, {1 | 2}], F[4, {3}]}
    ],
    PreFactor -> 1
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3},
  LoopMomenta -> {l1},
  UndoChiralSplittings -> True,
  ChangeDimension -> D,
  List -> False,
  SMP -> True,
  DropSumOver -> True
];

ampReduced = amp //
  FCReplaceMomenta[#, {p3 -> p1 + p2}] & //
  SUNSimplify[#, SUNNToCACF -> False] & //
  TID[#, l1, ToPaVe -> True, DiracSimplify -> False] & //
  DiracSimplify[#, DiracEquation -> False] &;
ampReducedFA = ampFA //
  FCReplaceMomenta[#, {p3 -> p1 + p2}] & //
  SUNSimplify[#, SUNNToCACF -> False] & //
  TID[#, l1, ToPaVe -> True, DiracSimplify -> False] & //
  DiracSimplify[#, DiracEquation -> False] &;

If[
  Simplify[ampReduced - ampReducedFA] === 0,
  Exit[10],
  Exit[11]
]
