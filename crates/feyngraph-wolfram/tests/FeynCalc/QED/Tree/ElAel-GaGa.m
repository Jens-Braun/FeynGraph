$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/QED_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"e", "e~"} -> {"A", "A"}, 0, $FeynGraphModel] /. {
  Parameter["ME"] -> SMP["m_e"],
  Parameter["ee"] -> -SMP["e"]
};

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[2, {1}], -F[2, {1}]} -> {V[1], V[1]},
      InsertionLevel -> {Classes},
      Restrictions -> QEDOnly
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True
];

SetMandelstam[s, t, 2 SMP["m_e"]^2 - s - t, p1, p2, -p3, -p4,
  SMP["m_e"], SMP["m_e"], 0, 0];

ampsq = (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  DoPolarizationSums[#, p3, 0] & //
  DoPolarizationSums[#, p4, 0] & //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify;
ampsqFA = (ampFA ComplexConjugate[ampFA]) //
  FeynAmpDenominatorExplicit //
  DoPolarizationSums[#, p3, 0] & //
  DoPolarizationSums[#, p4, 0] & //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
