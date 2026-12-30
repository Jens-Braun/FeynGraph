$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/QED_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$FeynCalcStartupMessage = False;
<< FeynCalc`

amp = FGFCAmplitude[{"A"} -> {}, 1, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["ME"] -> SMP["m_e"]
} // ChangeDimension[#, D] &;

ampReduced = amp //
  TID[#, l1, ToPaVe -> True] & //
  Simplify;

If[
  ! FreeQ[amp, FeynAmpDenominator] &&
    ampReduced === 0,
  Exit[10],
  Exit[11]
]
