$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[
  {"H"} -> {"g", "g"},
  1,
  $FeynGraphModel,
  OnShell -> True,
  PropagatorCounts -> {"b" -> 0}
] /. {
  Parameter["MT"] -> SMP["m_t"],
  Parameter["G"] -> -SMP["g_s"],
  Parameter["yt"] -> Sqrt[2] SMP["m_t"]/(2 SMP["m_W"]/SMP["e"] SMP["sin_W"])
} // ChangeDimension[#, D] &;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[1, 1 -> 2, ExcludeTopologies -> WFCorrections],
      {S[1]} -> {V[5], V[5]},
      InsertionLevel -> {Particles},
      Model -> "SMQCD",
      ExcludeParticles -> {F[3 | 4, {1 | 2}], F[4, {3}]}
    ],
    PreFactor -> -1
  ],
  IncomingMomenta -> {p1},
  OutgoingMomenta -> {p2, p3},
  LoopMomenta -> {l1},
  List -> False,
  ChangeDimension -> D,
  DropSumOver -> True,
  SMP -> True,
  UndoChiralSplittings -> True
];

ScalarProduct[p2, p2] = 0;
ScalarProduct[p3, p3] = 0;
ScalarProduct[p1, p1] = SMP["m_H"]^2;
ScalarProduct[p1, p2] = (SMP["m_H"]^2)/2;
ScalarProduct[p2, p3] = (SMP["m_H"]^2)/2;

amp2 = amp //
  DiracSimplify //
  TID[#, l1, ToPaVe -> True] &;
amp2FA = ampFA //
  DiracSimplify //
  TID[#, l1, ToPaVe -> True] &;

loopInts = {
  B0[SMP["m_H"]^2, SMP["m_t"]^2, SMP["m_t"]^2] ->
    1/(16*Epsilon*Pi^4) - (
      -2*SMP["m_H"] +
      EulerGamma*SMP["m_H"] -
      Log[4*Pi]*SMP["m_H"] -
      Log[ScaleMu^2/SMP["m_t"]^2]*SMP["m_H"] -
      Log[(-SMP["m_H"]^2 + 2*SMP["m_t"]^2 + SMP["m_H"]*Sqrt[SMP["m_H"]^2 - 4*SMP["m_t"]^2])/(2*SMP["m_t"]^2)]*
        Sqrt[SMP["m_H"]^2 - 4*SMP["m_t"]^2]
    )/(16*Pi^4*SMP["m_H"]),
  C0[0, 0, SMP["m_H"]^2, SMP["m_t"]^2, SMP["m_t"]^2, SMP["m_t"]^2] ->
    Log[(-SMP["m_H"]^2 + 2*SMP["m_t"]^2 + SMP["m_H"]*Sqrt[SMP["m_H"]^2 - 4*SMP["m_t"]^2])/(2*SMP["m_t"]^2)]^2/
      (32*Pi^4*SMP["m_H"]^2)
};

$Assumptions = {SMP["m_H"] > 0, SMP["m_t"] > 0};

amp3 = (amp2 /. loopInts) //
  FCReplaceD[#, D -> 4 - 2 Epsilon] & //
  Series[#, {Epsilon, 0, 0}] & //
  Normal //
  ChangeDimension[#, 4] &;
amp3FA = (amp2FA /. loopInts) //
  FCReplaceD[#, D -> 4 - 2 Epsilon] & //
  Series[#, {Epsilon, 0, 0}] & //
  Normal //
  ChangeDimension[#, 4] &;

ampsq = 1/2 (amp3 (ComplexConjugate[amp3])) //
  SUNSimplify[#, SUNNToCACF -> False] & //
  DoPolarizationSums[#, p2, p3] & //
  DoPolarizationSums[#, p3, p2] &;
ampsqFA = 1/2 (amp3FA (ComplexConjugate[amp3FA])) //
  SUNSimplify[#, SUNNToCACF -> False] & //
  DoPolarizationSums[#, p2, p3] & //
  DoPolarizationSums[#, p3, p2] &;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
