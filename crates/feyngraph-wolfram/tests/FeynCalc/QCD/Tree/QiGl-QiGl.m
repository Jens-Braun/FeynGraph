$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/QCD_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"u", "G"} -> {"u", "G"}, 0, $FeynGraphModel] /. {
  Parameter["MU"] -> SMP["m_u"],
  Parameter["gs"] -> -SMP["g_s"]
} // Contract;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[3, {1}], V[5]} -> {F[3, {1}], V[5]},
      InsertionLevel -> {Classes},
      Model -> "SMQCD"
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  Contract -> True,
  DropSumOver -> True
];

SetMandelstam[s, t, 2 SMP["m_u"]^2 - s - t, p1, p2, -p3, -p4,
  SMP["m_u"], 0, SMP["m_u"], 0];

ampsq = 1/(SUNN (SUNN^2 - 1)) (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  DiracSimplify //
  DoPolarizationSums[#, p2, 0] & //
  DoPolarizationSums[#, p4, 0] &;
ampsqFA = 1/(SUNN (SUNN^2 - 1)) (ampFA ComplexConjugate[ampFA]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  DiracSimplify //
  DoPolarizationSums[#, p2, 0] & //
  DoPolarizationSums[#, p4, 0] &;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
