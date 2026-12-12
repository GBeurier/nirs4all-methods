{ M. A. Kneen and H. J. Annegarn, Algorithm for fitting XRF, SEM and PIXE
  X-ray spectra backgrounds, Nuclear Instruments and Methods in Physics
  Research Section B 109/110 (1996), 209-213, DOI 10.1016/0168-583X(95)00908-6.
  FitBack and SetWidth below are a transcription of the published listing,
  pages 210-211. The command-line input/output is a separate harness. }
program WHEXFIT;
{$mode tp}
{$R+}

CONST
  pwhma =0.4;
  pwhmb =0.2;
  fitconst=5;
  Cenergy=4.123;
  Menergy=0.0204;
TYPE Spectras=ARRAY[1..1024] of Integer;
VAR Spec, Back : Spectras;
    Channel : Integer;

PROCEDURE FitBack;
  VAR i,j,width : Integer;
      T1,T2,T3,Count : Spectras; {Array[1..1024] of integer}
  PROCEDURE SetWidth(k:Integer);
    VAR Energy, WidthE : real;
    BEGIN
      Energy :=k*menergy+Cenergy; {Convert channels to energy}
      WidthE :=Energy*pwhma+pwhmb; {set width in energy scale}
      Width :=Round((((WidthE-Cenergy)/menergy)+fitconst)/2); {convert to channels}
      (*****fitconst is a fitted parameter meaning that the ball is slightly wider than the peaks
            Two main options are possible - 1. it is constant or 2. it also expands with energy.
            The optimum of these two has not yet been identified.*****)
    END;
  BEGIN
    For i :=1 to 1024 do begin {initialise}
      T1[i] :=32767; {max integer}
      T2[i] :=0;
      T3[i] :=0;
      Count[i] :=0;
    End;
    For i :=1 to 1024 do begin {minimise}
      SetWidth(i);
      For j :=-width to width do begin
        If ((i+j) >0) AND ((i+j) <1025) then
          If T1[i] <Spec[i+j] then T1[i] :=Spec[i+j];
      End;
    End;
    For i :=1 to 1024 do begin {maximise}
      SetWidth(i);
      For j :=-width to width do begin
        If ((i+j) >0) AND ((i+j) <1025) then
          If T2[i] >T1[i+j] then T2[i] :=T1[i+j];
      End;
    End;
    For i :=1 to 1024 do begin {smooth}
      SetWidth(i);
      For j :=-width to width do begin
        If ((i+j) >0) AND ((i+j) <1025) then begin
          T3[i] :=T3[i]+T2[i+j]; {sum}
          Count[i] :=Count[i]+1;
        End;
      End;
      Back[i] :=Round(T3[i]/Count[i]); {average}
    End;
  End; {Fitback}

begin
  if SizeOf(Integer) <> 2 then Halt(2);
  for Channel := 1 to 1024 do ReadLn(Spec[Channel]);
  FitBack;
  for Channel := 1 to 1024 do WriteLn(Back[Channel]);
end.
