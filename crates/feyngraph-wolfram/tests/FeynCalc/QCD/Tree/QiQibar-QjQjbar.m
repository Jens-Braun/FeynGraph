$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/QCD_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"u", "u~"} -> {"c", "c~"}, 0, $FeynGraphModel] /. {
  Parameter["MU"] -> SMP["m_u"],
  Parameter["MC"] -> SMP["m_c"],
  Parameter["gs"] -> -SMP["g_s"]
};

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[3, {1}], -F[3, {1}]} -> {F[3, {2}], -F[3, {2}]},
      InsertionLevel -> {Classes},
      Model -> "SMQCD",
      ExcludeParticles -> {S[_], V[1 | 2]}
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  DropSumOver -> True
];

SetMandelstam[s, t, 2 SMP["m_u"]^2 + 2 SMP["m_c"]^2 - s - t, p1, p2, -p3, -p4,
  SMP["m_u"], SMP["m_u"], SMP["m_c"], SMP["m_c"]];

ampsq = 1/(SUNN^2) (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify;
ampsqFA = 1/(SUNN^2) (ampFA ComplexConjugate[ampFA]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
