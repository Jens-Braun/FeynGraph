$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"e-", "e+"} -> {"W-", "W+"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["sw"] -> -SMP["sin_W"],
  Parameter["cw"] -> SMP["cos_W"],
  Parameter["MZ"] -> SMP["m_W"]/SMP["cos_W"]
} /. Polarization[x_, y_] :> Polarization[x, y, Transversality -> True] //
  Rationalize //
  Contract;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[2, {1}], -F[2, {1}]} -> {V[3], -V[3]},
      InsertionLevel -> {Classes}
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  Contract -> True,
  TransversePolarizationVectors -> {p3, p4},
  DropSumOver -> True,
  FinalSubstitutions -> {
      SMP["m_e"] -> 0,
      SMP["m_Z"] -> SMP["m_W"]/SMP["cos_W"]
    }
];

SetMandelstam[s, t, 2 SMP["m_W"]^2 - s - t, p1, p2, -p3, -p4,
  0, 0, SMP["m_W"], SMP["m_W"]];

ampsq = (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify //
  DoPolarizationSums[#, p3] & //
  DoPolarizationSums[#, p4] &;
ampsqFA = (ampFA ComplexConjugate[ampFA]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify //
  DoPolarizationSums[#, p3] & //
  DoPolarizationSums[#, p4] &;

If[
  Simplify[ampsq - ampsqFA /. SMP["cos_W"] -> Sqrt[1 - SMP["sin_W"]^2]] === 0,
  Exit[10],
  Exit[11]
]
