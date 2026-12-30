$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"u", "u~"} -> {"Z", "Z"}, 0, $FeynGraphModel] /. {
  Parameter["cw"] -> SMP["cos_W"],
  Parameter["sw"] -> -SMP["sin_W"],
  Parameter["ee"] -> -SMP["e"]
} /. Polarization[x_, y_] :> Polarization[x, y, Transversality -> True] //
  DiracSimplify;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[3, {1}], -F[3, {1}]} -> {V[2], V[2]},
      InsertionLevel -> {Particles},
      ExcludeParticles -> {S[_]}
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  List -> False,
  SMP -> True,
  Contract -> True,
  TransversePolarizationVectors -> {p3, p4},
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0}
] // DiracSimplify;

SetMandelstam[s, t, 2 SMP["m_Z"]^2 - s - t, p1, p2, -p3, -p4,
  0, 0, SMP["m_Z"], SMP["m_Z"]];

ampsq = (1/3^2) (1/2) (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify //
  DoPolarizationSums[#, p3] & //
  DoPolarizationSums[#, p4] &;
ampsqFA = (1/3^2) (1/2) (ampFA ComplexConjugate[ampFA]) //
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
