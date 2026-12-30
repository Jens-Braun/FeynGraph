$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"u", "g"} -> {"u", "g"}, 0, $FeynGraphModel] /. {
  Parameter["G"] -> -SMP["g_s"]
} // Contract;

ampGh1 = FGFCAmplitude[{"u", "ghG"} -> {"u", "ghG"}, 0, $FeynGraphModel] /. {
  Parameter["G"] -> -SMP["g_s"]
};

ampGh2 = FGFCAmplitude[{"u", "ghG~"} -> {"u", "ghG~"}, 0, $FeynGraphModel] /. {
  Parameter["G"] -> -SMP["g_s"]
};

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
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0}
];

ampGh1FA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[3, {1}], U[5]} -> {F[3, {1}], U[5]},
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
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0}
];

ampGh2FA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[3, {1}], -U[5]} -> {F[3, {1}], -U[5]},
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
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0}
];

SetMandelstam[s, t, -s - t, p1, p2, -p3, -p4,
  0, 0, 0, 0];

ampsqUnphys = 1/(SUNN (SUNN^2 - 1)) (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  DiracSimplify //
  DoPolarizationSums[#, p2, 0] & //
  DoPolarizationSums[#, p4, 0] &;
ampsqUnphysFA = 1/(SUNN (SUNN^2 - 1)) (ampFA ComplexConjugate[ampFA]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  DiracSimplify //
  DoPolarizationSums[#, p2, 0] & //
  DoPolarizationSums[#, p4, 0] &;

ampsqGh1 = 1/(SUNN (SUNN^2 - 1)) (ampGh1 ComplexConjugate[ampGh1]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  DiracSimplify;
ampsqGh1FA = 1/(SUNN (SUNN^2 - 1)) (ampGh1FA ComplexConjugate[ampGh1FA]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  DiracSimplify;

ampsqGh2 = 1/(SUNN (SUNN^2 - 1)) (ampGh2 ComplexConjugate[ampGh2]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  DiracSimplify;
ampsqGh2FA = 1/(SUNN (SUNN^2 - 1)) (ampGh2FA ComplexConjugate[ampGh2FA]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  DiracSimplify;

ampsq = 1/2 (ampsqUnphys - ampsqGh1 - ampsqGh2);
ampsqFA = 1/2 (ampsqUnphysFA - ampsqGh1FA - ampsqGh2FA);

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
