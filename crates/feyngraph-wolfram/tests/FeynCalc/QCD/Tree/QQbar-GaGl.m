$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"u", "u~"} -> {"a", "g"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["G"] -> -SMP["g_s"]
} // Rationalize;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[3, {1}], -F[3, {1}]} -> {V[1], V[5]},
      InsertionLevel -> {Classes},
      Model -> "SMQCD"
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0}
];

SetMandelstam[s, t, M^2 - s - t, p1, p2, -p3, -p4,
  0, 0, M, 0];

ampsq = 1/(SUNN^2) (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify //
  DoPolarizationSums[#, p3, 0, VirtualBoson -> True] & //
  DoPolarizationSums[#, p4, p3] &;
ampsqFA = 1/(SUNN^2) (ampFA ComplexConjugate[ampFA]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify //
  DoPolarizationSums[#, p3, 0, VirtualBoson -> True] & //
  DoPolarizationSums[#, p4, p3] &;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
