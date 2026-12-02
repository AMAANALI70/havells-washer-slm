# Project instructions

## Active student direction (latest user decision, 2026-11-11)

- The user clarified that the active path is the structured encoder trained
  with supervised labels from the original catalogue dataset. Use the frozen
  data/encoder_catalogue_v10_20261111 splits with 29,880 TRAIN, 3,939 validation,
  and 3,946 test requests. They preserve the original v8 request wording and
  split assignments with archived schema-10 labels. Five prior wording
  exclusions remain recorded in the manifest. Use request text as the sole
  model input and retain all 40 fields. Training inputs come from this TRAIN
  split only. Correction sets, replay mixes, Qwen targets, and Qwen losses are
  outside this baseline. The 104-request fitting proposal and all prior
  experiments are historical. Later soil and duration label revisions are a
  separate annotation version. The user authorized supervised training and
  left the choice of Colab, Kaggle, or the college server open. Use pretrained
  BERT-tiny with fresh structured heads and the existing supervised loss for
  three full TRAIN passes. Private Kaggle saved version 368355109 verified
  a Tesla T4, 29,880 TRAIN and 3,939 validation rows, finite optimizer steps
  1 and 25, and a successful step-25 recovery readback. The saved run finished
  in 435.0 seconds with 2,802 updates. Selected epoch 3 scored 2,562/3,939
  validation and 2,612/3,946 test exact matches. Final recovery readback passed.
  See PROGRESS.md and the saved version logs.

### Earlier student experiments and authorizations

- Latestauthorization2026-11-02: userexplicitlyauthorizes narrow3fix/cache
  reuse/startKDafterALLchecks, CONFIRMACTUALSTUDENTUPDATES+RECOVERYREADBACK
  beforecallingrunning,thenSTOPCHECKING. Newv2contextrestoresoriginal
  prefixesstoreMyCycle/PowerSaver;scopedSTAIN_REMOVERconstraint. Exactly3
  pilotprefixeschanged/other253identical. Verifiedsource merge253r10+2r9
  yields255actualscoresreusable,1freshmainanswer;27controls25cached/2new.
  4localroutingtestspass,24Kaggle tests/liveparity/27controls/full256 gate
  originalbyte-identicalstudentworker64updates/arm+2mechanics/arm. T4,
  40minteacher/1200sstudent/all40fields/actualprobabilities retained. Read
  doc/student-narrow-v2-kd-run-20261102.md. Specd998d3da5372d563cda264285
  744e9a0ad26dc005cb758a2feaf5956c9a55faf. Oneprivateversion11savedrun
  364770921 launched;actual24tests/7livecacheparity/27of27controls/256of256
  answerspass,255scores+25controlanswersreused,1freshmain+2freshcontrols.
  Independentstudentgatepassed;frozenparenteval/calibrationcompleted,
  alpha0.49909961223602295. Both2-updatemechanicsfinite/recoverypass.
  ACTUALFULLteacher_answerarm16/32/48/64optimizerupdates eachfiniteTRUE/
  recovery_readbackTRUE observed (64full+4mechanics totalsofar). Jobactive;
  postCEevaluation/secondKDarmfollowautomatically;KDarmstartup/completion/
  finalresultsunclaimed. STOPPEDCHECKINGimmediatelyperuseratfirstfullarm
  update/recoveryobservation. IAB2/tab30markedhandoff;immutable364770921.
  Prooflogs/student-narrow-v2-actual-updates-20261102.txt/.png. NoCPUmodel/
  critic/autoretry/promotion/monitor;userwillping. Preservepriorsavedversions.
- Lateststoppedruncheck2026-11-02: version364764603finished354.9s atteacher
  gate,253/256accepted,24/25controls,20tests/5cacheparity pass;242scores
  reused/14newanswers/0studentupdates/emptyarms.8of9originalerrorsfixed;
  STAIN_REMOVERstillinvalidoption;2newregressions:storeMyCycle becomes
  SELECT_PROGRAM insteadSAVE_FAVOURITE;PowerSaver becomesPOWER. Notquota/
  timeout/crash. PriorhandoffconfirmedonlyT4setup,notstudenttraining;
  futuretraininghandoffmustobserveALLteachergates+finiteactualstudent
  optimizerupdates+recoveryreadback beforecallingtrainingrunning.
  Fullsavedoutputlocalversion-364764603:640681byte58member evidenceSHA
  723975199b203fc00a3ef40a145529f2426204f93bc36d5075a35b2c41842694;
  CRC57payload/source/overlay/treeparity,256rawpolicy/253alignmentfinite/
  242unchangedscientificcache records independentlyverify. Read
  doc/student-batch-repair-stop-20261102.md. Narrowv2localcandidate restores
  originalprefixforstoreMyCycle/PowerSaver,stain-specificconstraint;
  exactly3changedinstructionstrings/other253unchanged,4routingtestspass.
  NOrealQwenvalidation/newnotebook/restart/trainingonthischeck. Preserve
  run/cache/artifacts;noautomaticretry/promotion/critic.
- Latestauthorization2026-11-02: fixALL9errors together/reuseverifiedscores/
  startTinyStoriescomparisononceALLcheckspass; shortupdates,confirmrunning
  thenSTOPCHECKING. Groupedprogramme+durationcontexts prepared,text-only
  retrieval;14changedprefixesincludeall9failures+5acceptedneighbours;
  242realscoreseligibleforreuse.25TRAIN-onlyteachercontrols+full256audit+
  cacheparity gate student; collectallsemanticerrorsandblockifanyfail.
  Separatecollector/driver/student;studentsecondgate verifiesall256raw/
  scores/order/spec. Originalstudentmathtailbyte-identical:64updates/arm,
  2discardedmechanics/arm,sameparent/all40fields/alpha/1200sstudent;
  40minteacher retained.3routingtests pass,20Kaggle tests gate actualwork.
  Read doc/student-batch-repair-kd-run-20261102.md. ACTUALLYLAUNCHED private
  savedversion10 "Batch9 repair - cached scores - matched KD", IAB2/tab27,
  T4x2/Internet/pinned2026-10-22environment/draftoff. Actualcodeemitted
  kaggle_t4_confirmed twoTeslaT4/15360MiB/GPU0only. STOPPEDCHECKINGperuser
  immediatelyafterexecutionconfirmed;teachercontrols/parity/repair/student
  updates/completionunclaimed. JobautomaticallystartsstudentONLYifallgates
  pass. Spec05edd63c8487ade2afd8635f932a19f6fb3c25b8d36bc82a6671e17339dcd1b8.
  IDnotcollectedafterconfirmation;locateuniqueversion10titleatfollowup.
  Preserveallpastartifacts;noCPUmodel/critic/autoretry/promotion/monitor.
- Latestresultscheck2026-11-02: fullteacher-only auditversion364639663
  FINISHED1002.0s,ALL256visited,247accepted/9errors (6policy/3schema),
  192newanswers/184newscoreforwards,63verifiedscores+1failedrawreused;
  all5livecontextparitychecks pass.0studentupdates/arms empty/noaccuracy
  comparison. Sixnamedprogramme cases POWER/MY_CYCLE/TWENTY_C/HOT_WASH/
  BED_LINEN/STAIN_REMOVER;3STARTvsSETdurationcases. Allerrorscollected,
  nofix/restart/newteacher/training performedonresultscheck. Read
  doc/student-full-teacher-audit-errors-20261102.md for9exactrequests/raw/
  expectedcommands. Full818079byteoutput locallyrecoveredversion-364639663;
  inner357005byte41member evidenceSHA59fcab0ff641c227596b2acdf3ed9aea4e59
  e6c63ecda61b913d7ecfe0db6c9b. CRC40payload/source/overlay/treeparity,
  all256prefix/raw/policy,247alignment/finitevectors,64originalcacherecords
  independentlyverify,zeroCPUmodelforwards. Trainingstillblockedpending
  groupedrepairs/review;preserveevidence,noautomaticrun/promotion/critic.
- Latestauthorization2026-11-02: userapproves fasterworkflow: auditALL256teacher
  answers inonepass, reuseverifiedcachedscores, repairerrors togetherbefore
  training, shortupdates, STOPCHECKINGONCERUNNING. Separate teacher-only T4
  auditorprepared; studenttrainingdisabled evenifallpass,pendingbatchreview.
  r8contexts/labels/models/orderunchanged.64r8cacheentries:63acceptedreal
  scores+1knownPOWERrejection;64actualprefix/63alignment/finite-scorechecks
  pass;5contextroute live-scoreparity gate reuse.192newanswers expected.
  Eightpurecachetests pass;9existing+8cachetestsgateKaggle.40minteacher,
  semanticfailurescollectedratherthanearlystop, operationalguardsretained.
  Read doc/student-full-teacher-audit-20261102.md. ACTUALLYLAUNCHED private
  savedversion9 "Full teacher audit - cache reuse - 256 rows", IAB2/tab25,
  T4x2/Internet/pinnedenvironment/draftoff; actualkaggle_t4_confirmed emitted
  twoTeslaT4/15360MiB,workerGPU0. STOPPEDCHECKING immediatelyperuser; runtime
  parity/completion/studentupdates unclaimed. Spec70471698dc0b7beaf763cfac
  032f2ca30547c8383687ecad8a66d2ae19276602;worker a5001f6dc4abad435f0c3ced
  d556a3f9b7658b500403e1845f9a6dafa07388b4. VersionIDnotcollected; inspect
  uniqueversion9titleatfollowup,neverblindrerun. No student,critic,CPUmodel,
  retry,promotion ormonitor. Preserveolderversions;startup proofinlogs.
- LatestSPINresultscheck2026-11-01, explicitDONOTRESTART + askspeedup:
  version364616263 FINISHED723.4s,28/28controls,64main generations/63accepted
  actualscores/1POWERprogramme rejection,0studentupdates/emptyarms/noaccuracy.
  SPINoriginalcase nowcorrect. "Leave the washer idle after selecting power."
  teacherrejects, existingpolicyexpectsSELECT_PROGRAM POWER/USER;originalcontext.
  Fullsavedoutputrecoveredlocalversion-364616263,113096byte28memberarchiveSHA
  4abe7279c1d15f9c6f9ab743d6e5938ab6b47bcf7f250b6cbafe77b758eff449;
  CRC27payload/source/overlay/parity,63finite scores/SPINfix/0updates verify.
  Nothingrestarted orfixed. Read doc/student-spin-programme-kd-run-20261101.md.
  Recommendnext separateboundedALL256teacher-onlyaudit (collectallfailures,
  studentstillblocked), verifiedper-prefixcache reuse, groupedrepairs then
  trainingafterallgates. This is aproposal, NOT activated/implemented/authorized
  GPUrunhere. Avoid another individualPOWERpatch/restart loop by default.
- Latestexplicit2026-11-01: fixSPINprogramme/startcomparisononcecheckspass,
  shortupdates, CONFIRMRUNNING THEN STOPCHECKING; userwillping. No monitor.
  Previous364609973finished/no neweractiveversion verified. Preparedr8scoped
  SPINprogramme context for1pilotrequest; numeric speed/timer and distinct
  combinedprogrammes preserved.251original/2ActiveSoak/1Whites/1DrumHygiene
  contexts unchanged.7routingtests/284tokenchecks max960pass.28realteacher
  controls gate fresh256answers/scores andmatched64updates/arm,40minute teacher/
  1200sstudent/allstrictgates retained. Labels/parser/models/math/order unchanged.
  Spec5129658c0254cd89b48d5617ff400c2f142f8f17d5d6bd1892718f2633f3e15b;
  worker03a171e270de12642a34ff3d7aba817682decd84cbc3e790f782ae530760042f,
  reversiblecontext/provenancepatch. Read doc/student-spin-programme-kd-run-20261101.md.
  ACTUALLYLAUNCHEDoneprivateKaggleversion8 "SPIN programme schema - 28 controls
  then KD", IAB2/tab22, T4x2/Internet/draftoff. Actualcode emitted overlayverified
  with preparedspec512965.../spinappendix27d9c6...after T4/inputgates. Jobexecuting;
  STOPPEDCHECKING peruser, willping. No teachercompliance/studentupdates/
  completionclaim. No monitor/retry/promotion. VersionIDnotcollectedafter
  confirmation; inspectversion8unique titleatfollowup, neverblindrerun.
  Startup log/screenshot saved under logs/student-spin-programme-kaggle-*.
- LatestDrumresultscheck2026-11-01, explicitDONOTRESTART: savedversion364609973
  FINISHED662.4s.24/24controls pass, main56generations/55accepted realscores/
  1invalidSPIN_SPEEDenum,0studentupdates/emptyarms; noKDcomparisonaccuracy.
  ActualDrumHygieneoriginalcase nowcorrectprogrammeDRUM_HYGIENE/USER. New
  "Please proceed with washing using spin." teacherSTART_CYCLE+rSPIN_SPEED,
  expectedprogrammeSPIN/USER, originalcontext. No restart/promptfix/scoring/
  training duringcheck. Read doc/student-drum-hygiene-kd-run-20261101.md.
  Fullsavedoutputrecoveredlocalversion-364609973;105136byte27memberarchive
  SHA14f4366ae4415e1cc8838556d45d568ec91f41ee60f8c0a32e5bb7c387022998;
  CRC26payload/source/overlay/parity and55finite score rows/drumcase/zero
  updates independently verify. No trainingrunning/promotion/newcheckpoint.
- Latestexplicit2026-11-01: fixDrumHygiene/startKDoncecheckspass, updates
  short; CONFIRM CODE RUNNING THEN STOPCHECKING, userwillping. No monitor.
  Oldr6finished/no neweractiveversion verified. Prepared scopedDrumHygiene
  programmecontext (1pilotrequest), preserves252original/2ActiveSoak/1Whites
  contexts, labels/parser/models/losses/order unchanged.5routingtests and280
  tokenchecks max960pass.24actualteachercontrols gate automaticfresh256scores
  andmatched64updates/arm. Teacher2400s/student1200s retained. Newr7roots end
  drum_hygiene_schema_r7. Spec5f3f55c6b71ecc275293f560a867109bbc1f3a5c04b8335083fbf2f9a00bb19f;
  worker0d54df6eb0cce2b77969ce6700670158dcb0f958f0932a918443dfa51d1de7f8,
  context/provenanceonly reversiblepatch. Read doc/student-drum-hygiene-kd-run-20261101.md.
  ACTUALLYLAUNCHEDoneprivateKaggleversion7 "Drum Hygiene schema - 24 controls
  then KD", IAB2/tab19;T4x2/Internet/draftoff verified. Actualruntime emitted
  kaggle_t4_confirmed twoTeslaT4/15360MiB, GPU0only. STOPPEDCHECKING peruser;
  userwillping. No teachercontrol/studentupdate/completionclaim. VersionIDnot
  collectedafterrunningconfirmation; inspectversion7unique titleatfollowup,
  neverblindrerun. Startup log/screenshot saved; no monitor/retry/promotion.
- Latestresultscheck2026-11-01: version364602586 FINISHED540.4s;21/21controls
  pass,48main generations/47accepted real scores/1invalidoption,0studentupdates/
  emptyarms. NoCEvsKDaccuracyresults. "Please proceed with washing using drum
  hygiene." teacherSTART_CYCLE+optionDRUM_HYGIENE; schemaexpectsprogramme,
  originalcontext used. Read doc/student-span-kd-status-20261101.md. Fullsaved
  outputrecovered locallyversion-364602586;95570byte26memberarchiveSHA
  162821e1f2c8a15caacc351487aa77a4e7df3df16d81ce14c64525f9aee9e199;
  CRC25payload/source/overlay/parity and47finite realscore rows independently
  verify. No trainingrunning/newcheckpoint/promotion. Resultscheck authorizes
  no newrun/promptfix. KaggleSuccessful=guardcleanexit, not comparisoncomplete.
- Latestcontinue2026-11-01: scopedr5version364537411 passed18/18controls and
  main24answers, stopped32generations/31scores/1invalidWHITEload enum,0updates.
  ActiveSoakfixed; newWhitesrequest used exactoriginalprompt. Fullsavedoutput
  recovered84827byte25member archiveSHAfdfb7230c8de739bce3db9fd0ac21eaae7331d320116e095d230c54539315542;
  CRC24payload/versionedsources/overlaypass. Independentaudit32tokenprefix/
  50context hashes/31finite score rows and15unchanged priorcommands passes.
  User sayscontinue: addscoped fixedcatalogue/schema context forWhites only,
  preserve WHITES vsWHITE_CLOTHS and7allowedloadtypes. Pilot253originalcontext,
  2ActiveSoak,1Whites.21TRAIN controls/4routingtests/277tokenchecks max960.
  ActualoneprivateT4x2version364602586, IAB2/tab16, creation21:47IST; nine
  tests/input/context/spec hashespass,21controls pending. Specff33f8b80331dde2e3566a0ee605e4d9f41d8757f9f1b7b25cd4849dd3e2e7b7;
  worker07f1668c194ae94192a701a3d5184d7ab70aa6ce8a9b7ed27399a78b894c2ef5,
  context/provenanceonly patch, math/sampler/calibration/eval unchanged. No
  labels/parser/outputrewrite/CPUmodel/critic/promotion or blindrunloop.
- LatestActiveSoak2026-11-01: globalr4prompt passed10controls but main8had2
  collateralerrors (soak→washminutes, NOT_COLD→inventedWARM);0studentupdates.
  Fullr4savedoutput recovered/CRC21payload+sources+overlayverified in version364533759.
  Prepare scopedr5teachercontext: namedActiveSoak requests get validated0452...
  context; other254/256requests retain exactoriginal9c26...prefix. Text-only
  contextretrieval never constructsanswers/usesgold.18TRAIN controls include
  original10+first8; allmustpass.3selectortests/274tokenchecks max960pass.
  Worker version changesonlycontext/provenance, reversiblepatch proves math/
  sampler/evaluation unchanged. WorkerSHA73845a024ddf6847ff51edf78f4c714bc5507deeb84175750ec5dd7a317f0293;
  spec7a94909acb7fa7d0e0ed71297352b3aba0818388fd53bc3b7e97dc0a7a43b4ae.
  Current taskresolve/continueongoing; r5savedversion5submitted, validation
  pending. Actualversion364537411 launched17:42IST, IAB2/tab13;T4/context/spec
  overlayverified. Draftoff/T4x2/Internet checked. No label/
  parser/outputrewriting/CPUmodel/critic/promotion. Read newdiagnosisnote.
- RESOLVED observedActiveSoak boundary2026-11-01: r4version364533759 onprivate
  KaggleT4 passes10/10actualteacher TRAIN controls, includingfailingrequest/
  otherActiveSoaksettings/pureonoff/ordinarySOAK/plainsoak/soakthenwash. No
  parser/label/outputrewriting; onlyvalidated globalteacherpolicy/JSONprompt.
  Newprompt0452e3225667d951e93d0e0a5a3ebb268150cbf00bb21cb4093558522afe5060;
  effective spec52682799f18110b4a8df1e09220fcbccffc23593f3b75f1c274de665ab988520.
  Mainfrozenworkerstarted (SHAfc8c2da5829591b3cd18485f4c1e69e982affb497ab138ddebadda20ab32c96f)
  for fresh256answers/scores, unchangedmatched64updates/arm.40minute teacher/
  1200s student/allstrictgates retained. Student0updates atcapture; don'tclaim
  comparisoncomplete/universalteachercorrectness. IAB2/tab12, rootends
  active_soak_format_r4. Prior3versions/failedr3probe/fullrecoverypreserved.
  Inspect currentlogs, neverblindrerun; no monitor/critic/automaticpromotion.
- ActiveSoak follow-through2026-11-01: prompt probe364531321 failed2/10;
  8invalid optionmaps, alsoSOAK→ACTIVE_SOAK;0scores/studentupdates. Savedoutput
  recovered/CRC18payload+sources+overlayverified locally in version364531321.
  Ongoing resolve/continue task: informed serialization correction beside
  originalsoakrule, explicit o/x arrays; same10controls/strictgate.266length
  checks max1037pass. OneprivateT4x2version364533759 launched17:27IST, IAB2/tab12;
  actualT4/input/prompt/spec hashchecks pass;teachercontrols pending.
  Prompt0452e3225667d951e93d0e0a5a3ebb268150cbf00bb21cb4093558522afe5060;
  spec52682799f18110b4a8df1e09220fcbccffc23593f3b75f1c274de665ab988520.
  Rootendsactive_soak_format_r4. No outputrewriting/labelchanges/blindretryloop/
  critic/CPUmodel/promotion. Read doc/student-active-soak-diagnosis-20261101.md.
- Latest2026-11-01 user asks diagnose/resolveActiveSoak and continueTinyStoriesKD.
  CPU TRAIN audit verifies codecfaithful,0exactwordingconflicts; current48rows
  (21on/21off option,6SET_SOAK), teacher95draws (45on/44off,6SET_SOAK).
  Prepare separate general teacher-prompt clarification, not label/parser
  rewriting. Ten TRAIN-only real teacher contrasts must all pass before fresh
  256answers/scores and unchanged matched64updates/arm.40minute teacher budget
  retained; prior2attempts/labels/caches intact. Read
  doc/student-active-soak-diagnosis-20261101.md. No critic, CPU model execution,
  skipped rows, target substitution, automatic prompt retries or promotion.
  266tokenizer/template lengthchecks pass max1021; oneprivateT4x2version364531321
  launched17:18IST (IAB2/tab11), draftoff. Effective speca92841d661ee8a4209f93e66b3e9f20658f0393cef5e332fa4d488058d4529fe;
  newpromptbfed004813aa445e97cfbd233a4f8f5d2768f72d3fc4463369a7fa9c94d78468.
  Actual overlay verified inlogs; frozen-teacher validation pending, no new
  student update claim. Inspect existing version; no automatic prompt retry.
- FINISHED40m fresh Kaggle attempt2026-11-01: version364525329 stopped at
  teacher-policy disagreement after309.0s; no training running from this job.
  private notebook tinystories-span-kd-comparison-private-20261101, IAB2/tab9.
  Actual T4 GPU0 only; all41input/3base-shard hashes/nine tests pass. Runtime
  records sole budget delta1800to2400, effective spec6903eb090edca524b48d05d82dee73be1a8080d3dc111c867fcef42c771a4f4d.
  Initial8fresh answers accepted/8real scoring forwards/zero disagreements;
  throughput1944.3972s (32.41min) passes2160s (36min) safety gate. Saved teacher
  block readback precedes progress emit. Second block16generations/15accepted
  scoring forwards/1disagreement, student0updates/emptyarms. Request
  v8:v8-train-29859 "Enable the Active Soak setting for my laundry": teacher
  ENABLE_OPTION/optionsACTIVE_SOAK, soak unspecified; current policy expects
  SET_SOAK/soaktrue/USER plus sameoption. No skip/relabel/substitution/retry.
  Root /kaggle/temp/student_span_kd_20261101_40m_r2; saved-output staging
  /kaggle/working/student_span_kd_20261101_40m_r2. Prior364521610 preserved.
  Saved output recovered and independently verified locally:47046byte17member
  archive SHA858a2b8cd8f2c7d4b158b0365ca2f43f2529e4394b3d6f2e01f3cf58b658f2c8;
  CRC/all16payload/source hashes, sole budget delta and all15accepted answers/
  finite probabilities pass. Receipt server-backups/student_span_kd_kaggle_20261101/version-364525329/local-verification.json.
  Read doc/student-span-kd-kaggle-20261101.md. Platform Successful means guard
  exitedcleanly, not studentcomparison complete. No monitor/further retry/critic/
  promotion. Resolve ActiveSoak policy/teacher disagreement before proposing run.
- Explicit2026-11-01 authorization: user approves raising teacher budget to
  40minutes and ONE fresh Kaggle attempt. Prepared distinct40m_r2 roots and
  notebook; retains sealed original spec/capsule and exact worker, with audited
  sole effective-spec delta teacher_phase_seconds1800to2400. Same90%gate now
  2160s; student1200s/256TRAIN/64updates per arm/models/losses unchanged.
  Prior stopped version364521610/eight real answers remain preserved. New
  version364525329 launched once16:55IST, Private/T4x2/Internet/draft off.
  Actual T4/budget overlay observed, effective specSHA6903eb090edca524b48d05d82dee73be1a8080d3dc111c867fcef42c771a4f4d;
  teacher/student progress not yet observed. Inspect logs, never blindly rerun.
  No automatic further retry/critic/CPU fallback/promotion/monitor.
- Kaggle result2026-11-01: private version364521610 stopped after239.8s,
  fixed throughput gate failed. Actual2TeslaT4, all41payload/base3shard hashes,
  nine tests pass; frozen Qwen8/8free answers accepted/8real scoring forwards,
  zero disagreements. Estimated1806.0505s exceeds1620s safety gate (90%of1800s).
  Student0updates/empty arms; no accuracy comparison/promotion/training running.
  Saved output recovered locally;34230byte15member archive SHA13472a34200a093ebff2f8c439d9368ac3c28016a3ca9e7a4bdd3a1986758650,
  CRC/all14payload/source hashes and all8policy answers/finite probabilities
  verify. Read doc/student-span-kd-kaggle-20261101.md; local receipt under
  server-backups/student_span_kd_kaggle_20261101/version-364521610/.
  Proposed teacher budget2400s only, unchanged90%gate/student/inputs/objective;
  NOT implemented/authorized/retried. No auto retry/CPU fallback/critic.
- Latest authorization2026-11-01: user says "fine, you can use kaggle then".
  This permits this prepared TinyStories comparison on private Kaggle T4,
  superseding Colab-only/no-Kaggle for this comparison only. Frozen capsule,
  scientific worker/objectives/256TRAIN/64updates per arm/teacher gates unchanged.
  New host adapter uses one visible T4, private multipart input and saved Kaggle
  outputs; no CPU/P100 fallback, critic, automatic retry/promotion or other jobs.
  Private input dataset tinystories-span-kd-private-20261101 created with all7
  files; private saved notebook version364521610 started once withT4x2/Internet,
  draft off. Actual2TeslaT4/15360MiB verified, one visibleGPU0 only; all41payload
  hashes/nine mechanics tests/3Qwen base shard hashes pass. Unchanged worker
  started at125.1platform seconds; teacher generation/student work not yet
  observed. No duplicate draft session; inspect savedversion/current logs.
  Read doc/student-span-kd-kaggle-20261101.md; inspect existing state before launch.
- Read-only exception2026-11-01: user asks to check Kaggle quota. Actual
  simrankalkeri Settings→Quotas shows GPU00:00/30hrs used (30remaining),
  TPU00:00/20hrs. No allocation/upload/run/settings change/migration. This
  authorizes the quota inspection only; no Kaggle training follows automatically.
  ImmediateT4 availability remains unchecked; preserve Colab artifacts/no critic.
- Latest2026-11-01 execution follow-up: user says finish upload/start once
  checks pass. Prior T4 expired; last saved staging had52,428,800/230,475,763
  capsule bytes and launcher NameError before model calls. Read-only current
  CPU staging finds no capsule/base/run/Drive. No CPU scoring/training.
  Preserved CPU session; cancelled runtime-deletion warning. New transport-only
  notebook1iQjR0Qva43j9eccog6sIiM6bnPgENiVh (IAB2/tab3), local
  model/student_span_kd_parts_20261101.ipynb, uses same frozen capsule/objective
  via six verified parts (five40MiB plus20,760,563bytes). ManifestSHA
  84c83b571e92d76d91e8ef84ba0a242b1450d5a5fc49384546b2089c7c569fd2.
  Actual fresh T4 allocation BLOCKED by Colab GPU usage limits. Dismissed via
  Close, never Connect without GPU. Screenshot logs/student-span-kd-gpu-limit-
  20261101.png saved. No teacher generations/scores/student optimizer updates,
  model promotion or monitor; do not claim running/currentT4. Preserve previous
  notebooks/Drive models. Recheck only on user follow-up; no automatic retry,
  alternate account/CPU/Kaggle/server fallback or critic.
- New execution request2026-10-31: user wants to test student-kd-alternatives
  and says continue. Separate256-TRAIN TinyStories teacher-answer CE versus
  teacher-answer+canonical-span-path Bernoulli KL pilot prepared;64updates/arm
  plus2mechanics/arm, same preserved parent SHA50be47755916e4d92616a74f84dabbcb26445cd7c47577106a25221d7b0e5d0b.
  Read doc/student-span-kd-pilot-20261031.md. Nine local mechanics tests passed;
  this is a narrower canonical-path probability objective, NOT full-vocabulary
  KL/GOLD or alternative-tokenization marginalization. Official GOLDv1.17.1
  source pinned; direct default-observed causal-shift fixture fails as expected.
  Capsule230475763bytes/42members SHA63946b4a171c990158c1d196dd1c020f03c2cfa5d2f449e96a159c704de9f87d;
  model/student_span_kd_20261031.ipynb code cells compile. NOT LAUNCHED: T4 was
  initially observed but browser recovery attached CPU; only public-base
  restoration ran there, cell29reports3shard hashes pass/zero forwards. No
  capsule upload/new Drive mount/teacher generation/student update observed.
  Browser observation/attachment failures block live progression; no current
  T4 availability claim. Existing notebook12gfdKLI5Vfis5FQV27ISOY6stP42k640
  cell28read-only probe/cell29public assets only; do not Run all. Inspect state
  before continuing. New teacher invalid/truncated/policy-disagreeing answers
  block student phase, preserve raw answers; no human-label substitution.
  Preserve historical gold+KD parent provenance/all40fields/current meanings,
  ColabT4-only training/scoring, no critic/retry/promotion/server/Kaggle.
- Latest user preference2026-10-31 reopens student architecture/method research:
  do not restrict advice to the encoder. User accepts combining Qwen-generated
  command answers and probability scores, prioritizing results. Preferred new
  proposal is teacher-answer CE plus actual probability KD; teacher-generated
  hard targets are KD, not a human-gold-only fallback. Read
  doc/student-kd-alternatives-20261031.md. TinyStories84.19% is substantive and
  should be a serious comparison candidate again. It historically used gold
  CE+KL; a KD-only continuation cannot erase that history. Proposed decoder
  alternatives: validated span-aware cross-tokenizer KD, then separately
  on-policy KD; a stronger encoder/teacher assistant are alternatives, not
  compulsory mainline changes. No teacher targets/scores, new model, run,
  capacity implementation or GPU authorization follows from brainstorming.
  Earlier encoder-only and human-gold fitting recommendations are historical
  where they conflict with this latest preference. Preserve all artifacts,
  all40fields/current meaning policies, Colab/T4 training scope and no critic.
- Diagnosis completed2026-10-31 after explicit user approval for CPU-only Colab
  saved-output/frozen-checkpoint inspection; this exception does not authorize
  CPU training or teacher scoring. Read doc/encoder-targeted-kd-diagnosis-20261031.md.
  Full Drive targeted archive49artifacts/75capsule files verified;50,578saved
  rows audited and1,157archived frozen predictions reproduce on CPU. Targeted
  control both188/319, same8/37hard TRAIN states fixed/29reversed;66/68candidate
  extras accompany legitimate options. Gold continuation covers9,008/19,734;
  each targeted panel gets one visit. Seven programme classes have zero raw
  TRAIN correct despite all their examples receiving replay. Local198867-byte
  compact evidence and87161-byte programme addendum verify; full archive/models
  remain in Drive. No retraining/Qwen calls/promotion. Next proposed work is a
  bounded TRAIN fitting diagnostic, then isolated loss/head/capacity tests;
  not another blind400-step continuation. Current CPU root is
  /content/encoder_targeted_diagnosis_20261031, notebook12gfdKLI5Vfis5FQV27ISOY6stP42k640
  cells21-27. Earlier T4-only remains for actual training. The user's2026-10-30
  approval for anything project-related in dedicated Drive backup folders
  supersedes the historical model-only scope; separate model stores retain
  their allowlist design. No critic/server/Kaggle/hardware action.
- Post-completion connection update2026-10-31: Colab blocks GPU reconnect due
  usage limits. Finished targeted results/reports were already recovered and
  model/full archive readback verified in Drive. Optional summary execution
  caused the reconnect attempt, not a new training job; dismissed without CPU
  fallback and replaced cell20with inert completion comments. Ephemeral-root
  survival now unverified; do not claim it is available or retryGPU/otheraccounts.
  Preserve durable Drive artifacts. Logs:encoder-option-targeted-reconnect-gpu-
  limit-20261031.png and encoder-option-targeted-complete-20261031.png.
- COMPLETED targeted run2026-10-31: user said continue; inspected existing
  pipeline rather than rerunning.48/48new Qwen panels strictly prefer gold,
 52cached reused, all coverage gates pass;17tests/eight mechanics updates pass.
  Both400-update arms complete800updates/298.084seconds; teacher241.614seconds.
  Validation BOTH188/319(58.93%), versus common176baseline. Targeted/control
  extras68/69, requests with extras35/34, requested41/55each, polarity11each,
  invalid8each, owner10/21targeted versus11control. No targeted accuracy/on-off
  gain; fails complete/extra-event/extra-request/owner/polarity-improvement gates.
  No promotion or new run. Read doc/encoder-option-targeted-results-20261031.md.
  Local59957-byte report bundle SHAd2b91fcae9c007a4843238c73ec4ab8c8e8e691b8c933ce2d894d6c4a54f0f2f;
  CRC/15manifest report hashes verified, but independent raw-prediction audit
  for THIS comparison remains pending. Full163367931-byte Drive archive
  SHAa9a6b05b488d7d27feec5b29f47ddaf3cabef472ad649ff3e00d773e6adee785
  and both model stores actually read-back verified; full raw/weights not local.
  Same notebook12gfdKLI5Vfis5FQV27ISOY6stP42k640 cell19complete, root
 /content/encoder_option_targeted_20261031; IAB2/tab11 inspection. No training
  running from this job; preserve prior inputs/runtime/artifacts. Older pending
  launch notes below are historical. No critic/extra scoring/reset/auto retry.
- Latest explicit authorization2026-10-31: score48new targeted panels with
  frozen Qwen, then if checks pass run400updates/arm on Colab T4, retain25%loss,
  check finite startup/recovery and leave for user ping. Read
  doc/encoder-option-targeted-run-20261031.md. Both arms use current176/319
  checkpoint7695759b57d1347d8fbd59692f9e39dea8829e32b2d6012831e6d117942efba2
  as common research initialization, not deployment promotion. Only100optionKD
  slots differ; gold/other300KD/alpha/model unchanged, both hard_fraction=.25.
  New5local tests pass;17Colab tests/eight mechanics updates (4perarm, including
  optionstep3) gate full800updates. Any new teacher disagreement blocks student
  work; no silent skips/relabel/probability invention/retry/promotion/critic.
  Restored pinned Qwen base in /content/encoder_option_targeted_setup_20261031,
  notebook cell18; all3shard hashes pass.75-file3972321-byte capsule
  SHAfaa14c28bb5c7a8a6fe83b90ae0ec159b1359e7100601917455fe8abae8dc58b;
  launch SHA49c2058eece6ec2a0c11f03c6d0a5077c0cf0636ab91b52bcf6ffe8a3ce9901f.
  Owned run/store name encoder_option_targeted_20261031 under /content,
  Havells_models and Havells_training_backups. Actual scoring/student launch
  pending at preparation; do not claim running before observed. No monitoring.
- Remaining-error diagnosis2026-10-31 complete: read
  doc/encoder-hard25-remaining-diagnosis-20261031.md.79/84validation extras occur
  alongside legitimate options;11real reversals (8final-vs-earlier wording,
 2omitted,1switched-off), while3other unavailable requested states are raw-correct
  and blocked by2value/constraint-invalid commands. Option-only gold replacement
  yields202/319(63.32%), programme alone213, options+intent+programme257; these
  are counterfactuals, not model scores. Programme mismatches54requests and13
  classes have0correct TRAIN programme predictions; no capacity ceiling claim.
  Consumed KD contrasts only2/37TRAIN reversals,3/76wrong requested states.
  Frozen T4 probe reproduces920predictions, zero updates/teacher/model changes.
  Earlier monitors miss option phases; fixed-final-checkpoint option-step head
  KD/gold norm ratios.185–1.688 do not support blindly increasing globalalpha.
  Recommend KEEP25%loss/model/alpha and test targeted option KD curriculum first.
  Prepared100TRAIN-only panels preserve31none/all40states,include37reversals+15
  extra-identity requests.52exact cached panels,48NEED_REAL_QWEN_SCORING; no
  invented probabilities. Local model/exports/encoder_hard25_targeted_contrasts_20261031/
  manifest.json; all candidate schemas/37opposite contrasts/100unique IDs checked.
  No new teacher scoring/training authorized by this diagnosis; not launch-ready.
  CPU65545-byte bundle SHA23819898f11eb1da709ca068887854d82eda96c4b224f345d56e567cbb9cae64;
  frozen279350-byte report SHA8a69f6e13fe336a6f98881cc7511a757ab8fd164e14b1a6c1a1c3737ca317cb4
  local and verified in project Drive encoder_hard25_remaining_20261031.
  Same notebook cell14CPU/cell15frozen probe complete, IAB2/tab9. No critic,
  runtime reset or model promotion. Programme/constraint repairs remain separate.
- COMPLETED hard25 comparison2026-10-31: read
  doc/encoder-option-hard25-results-20261031.md. Both400-update arms finished,
 800total/300.344seconds. Validation171to176of319 (53.61to55.17%); extra events
 111to84(-24.32%); correct requested41/55unchanged. CPU raw audit confirms same
 41correct states,27extra events removed,zero added;5whole-command wins/no losses.
  All14development gates pass, qualified=false/no promotion. Owner10/21, numeric
 21/21, invalid8, polarity11 unchanged. TRAIN requested2341to2340of2416: one
  SPECIAL_DETERGENT_MIX correction request flips OFFtoON; no universal recall
  preservation claim. TRAIN extras6542to5008 (1557removed/23new). Original dev
 1828to1886/3944,targeted70to75/214,R4development29to30/53. No additional run.
  Independent CPU audit verifies50578raw rows,43archive/65source/12data hashes,
  teacher probabilities/exact schedules/alpha,18Drive model-loading files and
  all comparisons. Local40473-byte audit receipt SHA311172078d84d6d355233f5d6a9237a21bc841c869a13c05cf5b5ed651ba1521;
  local48438-byte completion bundle SHAa036dedf4a06fd5812d56c3f10b4242a28075e38b5452229b8553ff98793fe32.
  Full163153823-byte archive SHA3d3a8abf5d0a4647e7b1ce2d4d23d356f5a010173e18d2bd8938fb521b2b2cdd
  verified in approved project Drive store encoder_option_hard25_20261031;
  full raw/weights not locally downloaded. Notebook same12gfdKLI5Vfis5FQV27ISOY6stP42k640,
  cell11complete,cell12CPUaudit complete, IAB2/tab8. No training running from this
  job; older active entries below historical. Preserve runtime/artifacts, no
  critic/teacher rescore/automatic retraining or promotion.
- ACTIVE2026-10-31 hard25 launch r2: all12Colab tests and4mechanics updates
  pass, zero model/recovery reload error, real frozen-cache/initial-model Drive
  readback verified. Full run is actually training on Tesla T4, same notebook
 12gfdKLI5Vfis5FQV27ISOY6stP42k640, IAB2/tab7 cell11, owned root
 /content/encoder_option_hard25_20261031. Last capture stratified_control275/400
  with finite losses/gradients; candidate400 follows automatically. Full-run
  step25recovery53952371bytes SHA28dd42659443158e20db386466a749187ad5a89ce1cd33d9ad03065ac9c8975f
  read-back verified in Havells_training_backups/encoder_option_hard25_20261031.
  No teacher calls, critic or automatic promotion. Stop polling now per user;
  user will ping. Inspect existing state at follow-up; never rerun/reset blindly.
  Final models/full archive/report bundle automatically backed up to the new
  dedicated model/project stores. Startup trace and screenshot saved under
  logs/encoder-option-hard25-startup-20261031.txt and hard25-running-20261031.png.
- New explicit authorization2026-10-31: implement25%hard-negative loss and
  start400updates/arm on Colab T4; check finite startup/recovery then leave for
  user follow-up. Read doc/encoder-option-hard25-run-20261031.md. Separate
  integrated loss/worker prepared; original sources/labels/teacher untouched.
  Three full-loss integration tests pass locally, including exact control and
  requested/other-gradient parity. Corrected KD schedule is identical for both
  arms; alpha fixed0.0034382220660395335. No teacher scoring/critic/auto promotion.
  Current T4 runtime and original initial weights verified;65-file3865357-byte
  capsule r2 SHAf3d2159e77e77e7f73acaffc26265514ea8b48c469dfb8fb857cf3f00069b036
  uploaded. Launch r2 SHA560511a4108fc0415b935c70f1b3c61d162b9828a6a330ba0c2ccd254eec5dd0.
  Owned root encoder_option_hard25_20261031; same name under Havells_models and
  Havells_training_backups. Initial storage/12Colab tests/4mechanics updates
  precede full800updates, with verified step25recovery and final archive in
  approved project Drive. Actual launch pending at preparation; do not claim
  running until observed. The user will ping; do not enable monitoring.
- Completed loss diagnosis2026-10-31: read
  `doc/encoder-option-loss-diagnosis-20261031.md`. Frozen T4 inference checks
  60222model/request pairs and exactly reproduces40148saved endpoint predictions;
  zero optimizer updates/teacher calls, no weights changed. Current coverage
  validation raw heads have120extras and44/55correct requested states; delivered
  remains111extras/41of55 and171/319commands. Related identities coactivate at
  >98% softmax confidence; only33/53option-bearing requests are even oracle-
  threshold separable with correct polarity. Presence balance gives median123x
  per-event requested weight; candidate KD cancels unchanged option states.
  Proposed next LOSS-ONLY comparison: same original initialization and corrected
  schedule,400steps/arm, fixed alpha0.0034382220660395335; requested full3state CE
  unchanged, absent term75%all-absent mean+25%per-request top2hard-absent mean.
  Explicit hard_fraction=.25 (prototype default.5 is NOT recommended run config).
  TRAIN detached option-head gradient probes show1.24–1.98x norm at initialization
  versus1.64–3.10x for50%; requested logit gradients exactly unchanged, but shared
  parameter/encoder effects and quality remain untested. Seven tests pass.
  Prototype not connected to trainer; integration/preflight and execution remain
  pending. Do not start training, rescore teacher or promote automatically.
  Local50350-byte report bundle SHA107853bfa5a9944dc9a32ca688cfb897a0797501273a43d60949fbd4c7e321f2;
  full39274710-byte diagnostic archive SHA40bfd70040d90f43210669b87e1c089e6b36b726909824e9ebbeeb669fdb3eb8
  verified in approved project Drive backup encoder_option_loss_diagnosis_20261031.
  Raw39206301-byte NPZ is in Drive archive, not locally recovered. Current
  notebook12gfdKLI5Vfis5FQV27ISOY6stP42k640 diagnostic cell8 complete, cell9 summary;
  no model training running from this diagnosis. Older running entries below are
  historical. Completed coverage result:doc/encoder-option-coverage-results-20261031.md.
- Latest task2026-10-31: user asks why extra options persist and what loss
  should change BEFORE retraining. No new training, critic or teacher scoring
  is authorized by this diagnosis. Local exact schedule audit: requested
  options are0.94825% of sampled slots, mixed-batch per-event weight ratio
  median123 (range43.29to639);10/400batches have no requested options.
  Only110/400KDpanels vary any option; corrected recipe varies241/8000
  head-panel pairs versus210/8000 control. Gold supervision still covers all.
  Seven local mechanics/probe tests pass; separate hard-negative loss prototype
  is NOT connected to a trainer. Actual logits/head-gradient diagnosis is
  running in new T4 session, same notebook IAB2/tab6 cell8, root
  /content/encoder_option_loss_diagnosis_20261031, zero optimizer/teacher calls.
  Thin60-file3847854-byte capsule SHA4ce8afd6c2469381b1b9669653fc6e093082b8b15c0e3cba0dedb3f81cbd379b;
  read-only initial/control/coverage weights from approved Drive stores,
  no Qwen download/rescore. Preserve current diagnostic state; do not rerun.
  The user's project-wide Drive approval includes its separate backup root
  MyDrive/Havells_training_backups/encoder_option_loss_diagnosis_20261031.
- Completion checked2026-10-31: corrected comparison finished800updates;
  both endpoints171/319 (53.61%), owner10/21,111extra-option events; no complete
  validation wins/losses between arms, failed acceptance/no promotion.
  Original diagnostic1837/3944 control versus1828 coverage. Full52-file202276387-byte
  archive SHA6c3e1da797f2bb0dc2db56e73957b9a3a4801e178533690005f310c051a36a18
  and teacher cache/models verified in Drive. Local150964-byte report/cache
  bundle SHAf667b00ca2e25ec961a57b05a64bef09e6f345da1ac6d38328ed16cb7ba27ac0.
  Independent CPU audit on Colab verifies50578raw rows, actual KD/schedules,
  all49parent+6overlay sources, recovery/checkpoint hashes, all comparisons.
  Its345536-byte receipt SHA6885336a246b470cd1bb80a5c8e4ab269386432ab374a6aa34a74b7250bde751
  is local at server-backups/encoder_option_coverage_fresh_20261030/
  independent-verification-colab-cpu.json. Full archive download remains pending;
  do not claim full raw/local weights available. Old Colab session expired;
  current diagnostic is separately restored from backed-up weights. No retrain.
- Active fresh run2026-10-30: user approved regenerating Qwen scores then
  training AND explicitly broadened Drive permission: "approve connection for
  anything this project related". For this run, project cache/recovery/reports/
  full archive backups are now permitted in the dedicated
  MyDrive/Havells_training_backups/encoder_option_coverage_fresh_20261030;
  model loading bundles remain separately allowlisted under Havells_models.
  This supersedes the earlier model-only restriction for this authorized run.
  New notebook12gfdKLI5Vfis5FQV27ISOY6stP42k640, IAB2/tab3 cell3 is running
  launch r3 SHA29b76c566fe0b59db16c88331d3e1092527d37f818ab125341cdea7c210a0462,
  owned root /content/encoder_option_coverage_fresh_20261030. All4input hashes
  and19preflight checks passed; real initial model and backup readback passed.
  Actual teacher scoring verified16/502panels,16gold-preferred,6/6wool
  anchors; measured remaining scoring1427.777seconds passes. No student update
  claimed yet. Startup trace/screenshot saved in logs/encoder-option-coverage-
  fresh-startup-20261030.txt and encoder-option-coverage-fresh-running-20261030.png.
  Automatic unchanged502-panel scorer precedes4mechanics and800full updates
  in two400-step arms. Never blindly rerun/reset/release. Heartbeat automation
  washer-training-completion was created ACTIVE but its saved configuration
  subsequently says PAUSED; the view tool returned "user rejected MCP tool
  call". Do not claim an active notification or override that rejection.
  User was informed to ping on completion. Verify finite updates/recovery when
  they appear, save results locally and check Drive backups, no auto promotion.
  Read doc/encoder-option-coverage-fresh-session-20261030.md.
- Latest authorization2026-10-30: user approved regenerating the same Qwen
  scores then the corrected comparison. New notebook12gfdKLI5Vfis5FQV27ISOY6stP42k640
  is on T4; pinned base all3 hashes pass,3capsule temporary uploads pending
  completion. Live new-account Drive permission is open; separate confirmation
  pending, model-only scope unchanged. Fresh combined launcher r1 prepared
  (SHA12f93f9bd6264df40d866a54b65cff43db525c27b4a342cc7612c745e490b668),
  root/store encoder_option_coverage_fresh_20261030, unchanged scorer then
  4mechanics/800full updates. No scoring/student updates/monitor yet. Read
  doc/encoder-option-coverage-fresh-session-20261030.md; do not rerun setup.
- New account update2026-10-30: actual read-only probe confirms Tesla T4
  15360MiB in separate notebook12gfdKLI5Vfis5FQV27ISOY6stP42k640. Old notebook
  is inaccessible to this account; no sharing request/change. Fresh /content
  contains only .config/sample_data; old replay root/cache/full archive absent.
  No teacher/student training started. Explicit question pending approval to
  regenerate the same502 Qwen panels (~27minutes measured), then the prepared
  two-arm comparison. Read doc/encoder-option-coverage-fresh-session-20261030.md.
  Preserve old cache-only launch pin and historical scores; a fresh cache must
  carry its real identity/provenance. Model-only Drive and no critic remain.
- Latest browser check2026-10-30: access now works, but one T4 connection
  attempt is blocked by Colab GPU usage limits ("Cannot connect to GPU
  backend"). Existing notebook session inventory showed Runtime disconnected;
  prior cache/archive survival remains unverified. No new training/teacher
  call or notification started. See logs/colab-gpu-limit-20261030.png and
  PROGRESS. Preserve the cache requirement, model-only Drive scope and T4-only
  direction; no CPU/Kaggle/server fallback or blind rerun.
- Latest execution request2026-10-30: start the corrected option-coverage
  comparison and notify on completion, Colab/T4 only (not Kaggle/server).
  Two400update stratified arms with unchanged model/loss/gold and only the100
  option KD slots changed are prepared; read
  `doc/encoder-option-coverage-run-20261030.md`. Four schedule tests/overlay
  hashes pass. No actual launch/notification yet: browser tool still says
  disabled even after user reported enablement and tool refresh. Do not
  bypass settings or claim running. Check preserved cache availability before
  launch; missing cache blocks, no silent teacher rescore. Model-only Drive
  restriction remains; verify finite updates/recovery before quiet handoff.
- New CPU diagnosis2026-10-30 found a consumed-KD schedule defect: both old200
  and broad100 option prefixes skip all31 focused no-option panels; broad
  positive coverage also misses4on/off states. Read
  `doc/encoder-semantic-replay-diagnosis-20261030.md`. Separate tested schedule
  proposal covers all31/all40states within the same option budget using real
  cached probabilities; existing sampler/runner/labels/caches remain unchanged.
  Four tests pass. No repair GPU run, head/capacity change or automatic
  promotion follows from diagnosis. Next proposed comparison isolates schedule
  coverage while retaining balanced gold replay, all40fields and actual KD;
  per-step gradient/loss or evidence-head changes are separate hypotheses.
  Raw/logit retrieval remains pending because browser access is disabled.
- Update2026-10-30: the model-only replay finished1600updates. All5 model
  folders/30 loading files are verified in Drive;8-file report bundle is local.
  Validation150/156/165/169 of319; best52.98% still fails critical/addition/rare
  gates and owner10/21. No promotion/retraining. Read
  `doc/encoder-semantic-replay-results-20261030.md`. Reports/49 source/12 data/
  47 historical hashes cross-check locally; raw predictions/cache/checkpoints
  remain pending download of318773877-byte72-file archive SHA2482b2cb5547ac3558ec882b6ea098324ae5aa5e84bce4c1ae17c6767656a8ae.
  Browser tool now reports local browser use disabled in Work settings; no
  bypass or runtime reset. Re-enable browser access and inspect existing state
  before retrieving; model-only Drive scope remains binding. Latest running
  statements below are historical. Full raw verification/release is incomplete.
- Active2026-10-30 model-only replay: user approved the live Drive connection.
  Mount and initial-model copy/readback passed; Colab8+2+3 checks pass. Tab3 on
  the same notebook, cell2 mounts Drive and cell3 runs the new launch. Owned
  root /content/encoder_semantic_repair_replay_model_only_20261030_r2;
  Drive model store MyDrive/Havells_models/encoder_semantic_replay_20261030.
  Teacher scoring is running on T4; no new student result yet. Preserve this
  active session and recover the full nonmodel archive locally before release.
  The first no-model preflight failure is backed up locally. Use the r2 launch;
  it creates the local test directory and reuses only an empty model-store root.
  Earlier model-only original launch and whole-run Drive proposals are historical.
- Update2026-10-30: the original r5 run completed1600 updates; reported endpoint
  validation150/156/165/169 of319. Its unexported archive/checkpoints were lost
  when Colab replaced the runtime. Only the completion log/summary is recovered;
  do not claim raw verification or available r5 weights. Read
  `doc/encoder-semantic-repair-recovery-20261030.md` before continuing.
- Latest storage restriction: the user permits Google Drive only for the model.
  The new model-only replay uses student worker r4 and a49-file capsule, with
  unchanged objective/schedule. Drive may receive only allowlisted model weights
  and essential loading config/tokenizer assets, never data, teacher caches,
  predictions, logs, optimizer states or full archives. Initial real-model
  storage verification precedes forwards; each completed full-arm model is
  verified before the next arm. Earlier whole-run Drive backup proposals must
  not be used. Full evidence must be downloaded/verified locally in the active
  session. Actual Drive connection/storage roundtrip/model work is pending;
  T4 base restoration passed and temporary input uploads are in progress.
- Active Colab r5 handoff: notebook13iRIRhvBP-ppDH2SOaoRzVqbEi8B8JCw
  cell2 is running under /content/encoder_semantic_repair_attempt_20261029_r5
  on Tesla T4. Both uploaded capsules/10 tests passed; actual Qwen scoring
  captured48/502 panels,48gold-preferred, including6/6 wool anchors. Full
  teacher coverage precedes automatic mechanics/matched-screen stages. No
  student updates/results or complete local backup at that capture. Inspect
  state/reports before any action; never blindly rerun setup/launch or release
  runtime before full archive verification. See the run note and PROGRESS.
- The user explicitly selected T4 GPU only for this Colab continuation. The
  fresh-session r5 launch restores the frozen assets and requires exact hashes
  before model execution. Teacher scorer r3 uses measured T4 time caps;
  student worker r2 fixes JSON roundtrip validation of an unspecified programme
  metadata key. Model architecture, objective and content gates are unchanged.
  Old ephemeral eight-score rows were cleared by a session reset and must not
  be invented/reused. Preserve the preflight failure traces and original
  capsules. No TPU/CPU training fallback or server access.
- The user has now explicitly asked to continue the diagnosed repair in Colab.
  The bounded broad-Qwen scoring and400-update2x2 continuation are authorized;
  see `doc/encoder-semantic-repair-colab-20261029.md`. Preserve previous artifacts,
  retain all40 fields and the existing encoder, and require actual teacher
  consistency/coverage plus mechanics gates before full training. No critic,
  college-server access, automatic retry/promotion or hardware action.
- Latest diagnosis request: the college server is unavailable to the user;
  use Colab for diagnosis/preparation. No server access or critic. Read
  `doc/encoder-focused-diagnosis-and-repair-20261029.md`: actual read-only T4
  inference reproduces680 archived predictions and finds TRAIN complete-command
  accuracy66.57% control/64.78% focused, alongside severe rare-programme gaps.
  Broader KD and stratified replay are proposed as separate matched factors;
  496 valid but unscored TRAIN comparison panels are prepared. Teacher scoring
  and the proposed400-update2x2 repair screen have not run; no automatic model
  promotion, capacity/family switch or repeat full training follows.
- Latest user meaning decision: “carefully wash these woollen clothes” selects
  WOOL programme and WOOL load, with inferred programme/expressed load sources.
  See `doc/wool-programme-policy-clarification-20261029.md`. Impact-only audit:
  6 TRAIN/1 validation/1 owner row; prepare a separate migration before reuse.
  Preserve historical scores/cache, the other careful/gentle rules and explicit
  programme overrides. The user-confirmed dirty/delicate rules remain intact.
- Completion update: the authorized focused supervised+KD run finished both
  arms at1,851 updates in328.53seconds, exit0. Local53-file backup and independent
  saved-prediction audit pass; read
  `doc/encoder-focused-training-results-20261029.md`. Selected validation is
  146/319 control versus148/319 focused, while owner requests regress11/21to7/21.
  Focused KD fails acceptance; neither new checkpoint is promoted. No training
  is running from this job. Diagnose saved errors before proposing another run;
  no repeat run, capacity change or critic is authorized by a progress check.
- Latest execution authorization: the user explicitly requested starting the
  supervised+KD student training on the college server and leaving it running
  for their later follow-up. Use the separately versioned policy data and
  matched control/focused runner documented in
  `doc/encoder-focused-training-run-20261029.md`, on owned drive3/GPU1 only.
  This supersedes the earlier pending-training status below for this one run;
  it authorizes neither another family/capacity change nor automatic promotion.
  Verify actual finite updates and a recovery checkpoint before handing off.
  No critic. Preserve all earlier data, checkpoints, scores and unrelated jobs.
- Latest explicit user override: **do not use a critic**. Stop the active critic
  agent and do not request further critic/delegated reviews. The parent handles
  preparation, code/data checks and user clarification directly. Existing critic
  reports remain historical evidence; their technical guards still apply.
- For forward student/model selection, assume the user's ESP32-S3 kit. Earlier
  WROOM experiments remain historical evidence; do not use that older inventory
  to block S3 host preparation or claim that it measures S3 performance.
- The single development mainline is the compact pretrained encoder with
  structured command/numeric heads, continuing the current BERT-tiny-based
  prototype. TinyStories is a frozen comparison/rollback artifact, not a
  parallel training workstream. See `doc/student-mainline-decision-20261029.md`.
- This is not promotion of the current47.26% checkpoint. Diagnose saved
  field/intent errors and deployment budgets before more GPU training; retain
  all40 schema10 fields, gold plus verified Qwen distillation, deterministic
  decision boundaries and prior frozen artifacts. No new capacity/family change
  or GPU run is authorized merely by choosing this path.
- The user reconfirmed ESP32-S3 N32R16 as the final offline target, with Wokwi
  planned for deployment checks. Prioritize semantic quality; the desired
  maximum text-command response time is about five seconds. This is a target,
  not measured latency. Confirm actual/simulated capacity and record device
  measurements before claiming physical fit or speed. Existing baselines stay intact.
- Latest wording clarification: "Make the wash last 18 minutes" requests
  START_CYCLE with wash_duration=18/USER. This supersedes the setting-only
  proposal for that wording in the frozen repair-policy draft. Explicit
  setting-only/wait instructions remain distinct. Prepare a separate versioned
  impact review; do not edit frozen labels, caches, policy inputs or scores.
  See `doc/student-recommendation-20261029.md`.
- The user further confirmed declarative duration wording ("I want washing to
  take18minutes", "The wash should last18minutes") also requests START_CYCLE,
  unless explicit setting-only/wait wording says otherwise. Review affected
  rows in the separate migration; retain frozen historical labels and scores.
- Latest soil correction: "wash these dirty clothes" means START_CYCLE with
  HEAVY soil; dirt alone must not select the HEAVY programme. This supersedes
  the earlier same-day "both" decision. "Wash these dirty clothes gently"
  retains HEAVY soil and explicitly selects GENTLE/USER. The user confirmed
  "wash these dirty delicate clothes" means GENTLE/INFERRED, HEAVY soil/USER
  and DELICATE load/USER. See `doc/soil-programme-policy-clarification-20261029.md`.
  Preserve explicit overrides and review affected TRAIN/cache/evaluation
  families separately; no keyword patch, historical label edit or score rewrite.
- Unspecified semantic settings are to be resolved later from configured
  programme/machine defaults in the deterministic layer, limited to the
  requested operation and constrained by capabilities/state/explicit exclusions.
  Preserve user/inferred values and the original unspecified semantic fields;
  track default-derived execution values separately. Do not teach defaults as
  expressed requests or blanket-fill settings on STOP/query/partial updates.
  Actual default values/resolver implementation remain pending.
- Earlier on2026-10-29 the user requested an independent critic. That request
  is superseded by the no-critic instruction above. Retain the findings in
  `doc/encoder-repair-critic-review-20261029.md`:
  historical mixed rejection/accepted KD is blocked; a separate matched runner
  must explicitly prepare the verified accepted-conditional objective before
  GPU allocation. Policy/loss implementation and run-specific budget gates
  remain pending; no new GPU launch follows from the critic request alone.
- The subsequent matched400-update loss screen completed and failed acceptance;
  see `doc/encoder-loss-screen-results-20261029.md`. Its new runner used the
  reviewed accepted-conditional objective. Next proposed work is saved-checkpoint
  option-score diagnosis; no repeat training or capacity change is authorized
  by the latest advice discussion.
- The subsequent CPU option-score audit completed: all1256 saved predictions
  reproduce exactly; suppression and option identity/polarity weakness coexist.
  Read `doc/encoder-option-score-audit-20261029.md` before a repair. Existing
  accepted-conditional Qwen guidance has47 option-positive panels among489 and
  zero unrequested-option alternatives. A focused extension on existing TRAIN
  requests is proposed, not implemented or authorized for GPU scoring/training.
- The user subsequently reaffirmed combined supervised+KD training and requested
  access to the college server for this workstream. Read-only SSH to hpz8w6
  (`user@10.2.0.27`) succeeded; use drive3 and physical GPU1 only after a fresh
  availability/identity check, preserving the recorded None/skip environment
  choice. Read `doc/encoder-college-server-preparation-20261029.md`. No new GPU
  job, prepared capsule or run-specific budget follows from the connection
  check; local policy/cache preparation and parent validation remain pending.
  Never put credentials in project artifacts or stop unrelated processes.
- Focused preparation and the bounded college preflight now pass; read
  `doc/encoder-focused-kd-preparation-20261029.md`.256 existing TRAIN requests
  cover every option/on-off state;4231 broad policy-review flags are not4231
  confirmed errors. Eight actual frozen-Qwen panels rank gold highest in both
  comparison sets; two student supervised+KD test updates have finite gradients
  and exact full-checkpoint reload. These are mechanics only. The new project is
  `/home/drive3/user/encoder-focused-kd-20261029`; preserve older projects and
  the smoke checkpoint. At that preflight handoff, full teacher scoring, policy
  adjudication and a full student repair were pending. The latest separately
  authorized run above supersedes that status: full scoring passed254 common
  panels, versioned policy data is prepared, and actual student startup reached
  50 finite updates with a step25 recovery checkpoint. No critic or automatic
  promotion; completion/quality review remain pending.

## Purpose and current milestone
1. This repository studies pretrained Transformer inference on a small ESP32-class microcontroller.
2. The current physical board and deployment target is the DOIT ESP32-WROOM-32 / ESP32-D0WD-V3 in `doc/context.md`.
3. The immediate milestone is running `prajjwal1/bert-tiny` pretrained encoder inference on that board.
4. The first output is a reproducible pooled `[CLS]` vector and measured memory and latency.
5. Pretrained BERT-tiny is an encoder; it is not a washing-machine command classifier.
6. Do not describe its vector output as a validated intent or a machine instruction.
7. A later milestone will fine-tune a command understanding model using the v5 dataset.
   Host fine-tuning and matching rowwise INT4 QAT now have measured results.
   The ten user phrases exposed weak generalization; keep them out of training
   for the recorded comparison and retain the pretrained device baseline.
8. The long-term goal is offline natural-language control for a Havells washing machine.
9. A deterministic decision layer must validate any inferred command before hardware control.
10. No present firmware in this repository should actuate a motor, heater, pump, valve, or lock.
    The separately authorized SG90 indicator experiment may later actuate that
    isolated demo servo after its model, decision, wiring, and PWM gates pass.

## Manual power and cycle wording (latest user update, 2026-10-22)
- Physical power-on and power-off remain manual. Within this project's washer
  command interface, ordinary "turn on the washing machine" means run the wash
  cycle and "turn off the washing machine" means stop/pause washing, preserving
  its progress. These aliases never request electrical power switching.
- Start/resume share the ordinary run goal: a deterministic layer must use
  verified machine state to start an idle/ready washer or continue a paused
  cycle, and must not toggle an already running washer into pause. Stop/pause
  share the ordinary hold goal, retaining the unfinished cycle. Actual state
  sensing and controller integration are not implemented by this policy.
- Explicit cancellation, starting again from the beginning and continuing a
  specific unfinished cycle must not lose their meaning through a blind label
  merge. Preserve their requirements or reject unsupported requests. Explicit
  mains/supply power operations remain outside scope. Option enable/disable
  remains separate: "turn off steam" must not stop the cycle. Negated wash
  requests must not become starts merely because they contain "turn on".
- See `doc/washer-cycle-wording-policy-20261022.md`. The prepared schema-9
  power-to-rejection corpus implements the earlier policy and is superseded as
  the next training target. Preserve it, all frozen v8 datasets, checkpoints,
  firmware and scores. A separately versioned schema-10 contract/dataset migration
  is prepared and a separate teacher comparison has completed. Existing old models do not
  acquire these aliases through documentation. Preserve all catalogue settings
  and require checkpoint/consumer schema versions to agree.
- The current candidate-size screen assumes the planned ESP32-S3 N32R16
  profile; it does not confirm that board is physically present. Larger model
  parameter count, INT4 weight estimates and host quality do not establish
  firmware fit, latency or safe appliance execution.
- On 2026-10-23 the user authorized continuing teacher preparation/training on
  the new hpz8w6 workstation (10.2.0.27), allowing drive2 or drive3 and choosing
  login environment selector 18, None/skip. Use the new drive3 project
  `/home/drive3/user/gemma-policy-r3-20261023`, a project-local venv and allocated
  physical GPU 1 after checking availability. Keep caches, temp, tmux, datasets,
  logs and checkpoints on drive3 and never stop unrelated processes. This newer
  run-specific location supersedes the previous workstation's drive1-only
  scope for this run. No credentials may be written into project artifacts.
- The separate schema-10 pilot/data and teacher run are documented in
  `doc/teacher-policy-run-20261023.md`. All 40 fields and catalogue settings are
  retained. Ordinary run/hold is shared; explicit new/same-cycle/termination
  requirements remain distinct. Earlier schema-9 rejection data and v8 runs
  stay unchanged. The run completed but fails acceptance: candidate 92.47% versus
  control 93.31% on revised original development, 175/214 on new targeted and
  11/17 known user requests. Both checkpoints and reports are verified locally;
  no teacher promotion or distillation. The authorized SSH session is closed.
  Read `doc/gemma-policy-review-20261023.md` before further repair; ordinary
  on/off rejection balance, historical option corrections and duration scope
  remain unresolved. Training success is not teacher/hardware qualification.
- On 2026-10-24 the separately authorized R5 comparison completed on hpz8w6
  GPU 1/drive3 and was independently verified locally. Read
  `doc/gemma-policy-r5-diagnosis-20261024.md` before another teacher repair.
  Candidate versus matched replay control: 3,769 versus 3,780 of 3,946
  original complete commands; 156 versus 159 of 214 previous targeted; 13
  versus 11 of 21 known user development requests. Original wrong cycle scope
  and unrequested starts increased. R5 fails acceptance; neither new arm is a
  qualified teacher and no teacher-generated distillation or appliance action
  follows. Both selected checkpoints, raw results and logs are backed up under
  `server-backups/gemma_policy_r5_20261024`; the one-run SSH session is closed.

## End-to-end architecture
11. User text and relevant machine state enter a context builder.
12. A tokenizer converts supported text to BERT token IDs.
13. The encoder produces a semantic representation.
14. A future task head will decode intent and parameter slots.
15. The decoded fields form a canonical semantic command.
16. The decision layer checks capabilities, limits, state, and safety rules.
17. A machine adapter translates an approved command to a controller operation.
18. The hardware interface alone may communicate with physical actuators.
19. Keep the encoder and physical control boundaries explicit in code and documentation.
20. A single intent class cannot represent all fields in the canonical command schema.

## Hardware inventory and evidence
21. The user clarified that the available board is the original ESP32-WROOM-32, not an ESP32-S2.
22. It is a DOIT development board with a USB-to-UART bridge on COM5 when connected.
    A previously mentioned ESP32-S2-WROOM is not currently available for physical tests.
23. Do not guess GPIO wiring, supply voltage, or the serial port.
24. The current board is identified in `doc/context.md` as ESP32-D0WD-V3, revision 3.1.
25. `doc/context.md` records its ESP-IDF 5.5.5 build and COM5 flash and monitor tests.
26. Its measured free heap was about 305 KB with a 172,032-byte largest block.
27. Its 168 KiB allocation succeeded while a 170 KiB allocation failed.
28. Its 100,000-byte synthetic INT4 blob was read from flash with a 16 KiB RAM buffer.
29. Those measurements demonstrate a storage technique on the current physical ESP32 board.
30. They do not establish the new BERT firmware's heap, timing, or numerical output.
31. Record a fresh boot, heap, largest-block, and inference result before claiming success.
32. `doc/SLM.docx` describes a separate tiny TFLite Micro compatibility experiment.
33. Its TFLite results are not evidence of BERT-tiny execution.

## Required hardware for this milestone
34. Use the confirmed DOIT ESP32-WROOM-32 board with a 4 MB physical flash chip and no recorded PSRAM.
35. Use a known-good data-capable USB cable and a computer with a working USB port.
36. Use the board's USB-to-UART port; COM5 was observed, but confirm the port before flashing.
37. Provide stable board power through the approved development-board input.
38. No additional PSRAM, SD card, cloud connection, or washing-machine wiring is required.
39. A serial monitor is required to capture model fingerprint, memory, and timing output.
40. If the ESP32 has insufficient RAM, first reduce activation use or sequence length.
41. Do not assume PSRAM is present or switch targets without documenting the change.

## SG90-360 demonstration scope
- The user owns a TowerPro SG90 360-degree continuous-rotation servo, tested it
  separately, and selected the available ESP32-WROOM-32 for this experiment.
- The user reports the servo connected at the computer on GPIO18, powered
  from the ESP32 board 5 V/VIN pin with joined grounds. Do not claim successful
  physical motion without a fresh observed result.
- Use "set spin to 800 rpm" as the first v5-schema input. The servo is a visible
  accepted-command indicator; it cannot reproduce an 800 rpm washer spin.
- The v5 spin values are 400, 600, 800, 1000, and 1200 rpm plus qualitative
  LOW/MEDIUM/HIGH. "Rotate 20 rpm" is outside this schema and must be rejected
  unless the dataset, parser, and machine capabilities are deliberately revised.
- Keep model JSON, deterministic approval, machine-specific operation, and
  servo signal generation as separate observable stages.
- Require a matching RPM in the original text, a supported value, and no extra
  predicted operation for the first servo experiment. Low-confidence or
  contradictory predictions must produce no action.
- The current demo threshold is 0.30, selected from small synthetic held-out
  acceptance sets. Treat it as an experiment, not a product calibration.
- On 2026-10-18 the user explicitly authorized an isolated, unloaded SG90
  bench test using the current board 5 V/VIN supply and removed the separate
  supply requirement for this test. Do not request that authorization again.
  Keep the recorded GPIO18 and joined grounds explicit. Bounded manual pulse
  probes may establish calibration; record the user's observed neutral pulse,
  motion pulse and direction before enabling command-triggered rotation.
  An unobserved trial pulse is not a measured neutral. Do not assume an
  arbitrary pulse corresponds to an exact servo RPM.
- On 2026-10-19 the user requested a simple rotation test at whatever speed
  the servo produces, following their observed clockwise motion at 1500 us.
  For this isolated test, permit explicit pulse-only arming from that recorded
  motion observation without a neutral search. An approved command may send
  the observed pulse for at most 500 ms, then disable the PWM signal. Retain
  the model/decision gates and disarmed boot. Record neutral as uncalibrated;
  disabling PWM is not a measured physical stop or an RPM measurement.
  The optional calibrated-neutral mode retains its observation requirements.
- On 2026-10-19 the user clarified that the goal is an integrated continuous
  command-to-servo demo, and explicitly chose the servo's available speed
  instead of real requested RPM. Continuous PWM is therefore authorized for
  this isolated demo until pause/stop, console exit or board reset; this
  supersedes the prior 500-ms-only restriction for continuous mode. Preserve
  disarmed boot, the recorded observed 1500-us CW profile and model/decision
  boundaries. The console may arm that recorded profile via explicit --demo
  startup without a new neutral search; arming itself must not generate PWM.
  Keep the frozen v8 model/schema and raw predictions unchanged. A separately
  identified demo adapter may combine a confident BERT spin intent with an
  explicit text RPM in 0..1500 (including 200); report the numeric source and
  actual servo RPM as unmeasured. Model rejections, extra inferred operations
  and contradictory text remain blocked. Never report the adapter's numeric
  extraction as BERT correctly predicting that RPM or claim arbitrary-command
  generalization. Pause/resume/stop/start actions require their corresponding
  accepted model intent and supported single-action text.
- On 2026-10-19 the user reported that the continuously driven servo moves
  through a short angle and then holds. Treat the earlier SG90-360 identity
  as unverified pending label/purchase evidence or demonstrated full turns.
  The current session log confirms continuous mode and driver acknowledgment,
  not a measured waveform or physical rotation. An earlier calibration log
  reports 1550 us as stopped and 1600 us as CCW motion; these short trial
  observations do not establish continuous-rotation behavior or true neutral.
  Distinguish a position servo from a continuous servo near neutral before
  further firmware changes or physical success claims. Do not silently turn
  back-and-forth angle motion into a claim of continuous revolutions.
- The user's subsequent product screenshot matches the REES52 SG90 9g,
  SKU RS5607, whose seller specification explicitly states 180-degree
  rotation. Together with the reported angle-and-hold behavior, use a
  positional 180-degree servo as the current hardware description; the
  earlier SG90-360 assumption is superseded. The 110/130 rpm specifications
  quoted for TowerPro's different continuous model do not apply to this unit.
  The recorded profile now marks continuous_rotation_supported=false.
  Continuous-demo startup must reject this known-incompatible profile before
  flash/serial/arming. A back-and-forth sweep can be a separate visible demo,
  but do not implement it as an undisclosed replacement for full revolutions.
- The physical indicator demo additionally requires the SG90-360,
  signal/power/ground leads and the ESP32 board. Board 5 V/VIN power is
  authorized for this isolated bench test; an external supply is optional. A
  tachometer or encoder is required only if measured servo RPM is claimed.
- If motion completion matters, add feedback hardware. Command issuance alone
  proves only that a signal was sent, not that the servo moved correctly.

## Software and source of truth
42. The local ESP-IDF installation recorded in `doc/context.md` is version 5.5.5.
43. The local framework path recorded there is `C:\Espressif\frameworks\esp-idf-v5.5.5`.
44. The local tools were installed under `C:\Users\simra\Documents\Espressif`.
45. Local paths are environment details; do not hard-code them in portable project files.
46. Build the firmware with the ESP-IDF target `esp32` for the current board.
47. Use `esp32_project/sdkconfig.defaults` for reproducible non-secret defaults.
48. Use `esp32_project/partitions.csv` for the 4 MB layout.
49. The model source is `prajjwal1/bert-tiny` on Hugging Face.
50. Preserve its attribution and MIT license reference in the README.
51. Record the model revision used when exporting a binary.
52. The local `models/bert-tiny/vocab.txt` is the tokenizer vocabulary input.
53. The source model is generic pretrained BERT; no task head is included in phase one.

## Model-export contract
54. Export weights only from the named pretrained source, never from random initialization.
55. Keep model downloads and large generated binaries out of Git.
56. Emit a machine-readable metadata file and generated C descriptors with each binary.
57. Record tensor names, shapes, offsets, element counts, quantization scales, and hash.
58. Keep every exported tensor's byte range within the binary bounds.
59. Preserve BERT's learned token-type embedding for segment zero.
60. Preserve BERT's actual LayerNorm parameters and epsilon.
61. Apply each tensor's own dequantization scale, including biases and normalization tensors.
62. Treat model weights as read-only flash data.
63. Verify the generated C tensor descriptors against metadata before a firmware build.
64. Verify the binary byte count before inference starts.
65. Fail export on missing, extra, or mismatched tensors.
66. Quantization must use a documented signed INT4 packing convention.
67. The current convention is low nibble first and high nibble second, each in [-8, 7].
68. Document any change to quantization or tensor layout before changing firmware code.
    The rowwise INT4/float-vector simulation in `model/train_structured_bert.py`
    is host-only. The present C model binary still uses per-tensor INT4.
69. Keep the maximum sequence length explicit in both exporter and firmware.
70. Use the full pretrained vocabulary unless a separately validated pruning step is requested.

## Inference correctness
71. A build success alone does not prove valid inference.
72. First record a floating-point reference output on the host.
73. Then evaluate the quantized model on the same token IDs on the host.
74. Compare quantized output to the floating-point reference and report its error.
75. Compare device output to the host quantized output for at least one fixed test sentence.
76. Keep tokenizer outputs identical on host and device for fixed ASCII test sentences.
77. Record actual token IDs, not only a decoded text string.
78. Preserve `[CLS]` and `[SEP]` placement and attention mask semantics.
79. Do not claim general Unicode tokenizer parity from ASCII tests.
80. Reject token IDs outside the exported vocabulary.
81. Reject malformed or missing model data before any weight read.
82. Keep scratch buffers bounded by explicit compile-time dimensions.
83. Measure the ESP32's largest free block immediately before allocating the context.
84. Report allocation failure clearly instead of continuing with a null pointer.
85. Time only the intended inference interval and state whether tokenization is included.
86. Capture free heap and largest block before and after inference.
    With Newlib nano formatting enabled, use supported integer format specifiers and check the real serial log.
87. Preserve numerical reference files alongside the exporter source.
88. Never label a numerical output as a semantic classification without a trained head.

## RAM and flash design
89. Keep the packed INT4 model in flash, not a full float copy in RAM.
90. Dequantize matrix weights by row or directly during multiplication.
91. Keep small temporary vectors in bounded SRAM buffers.
92. Do not allocate the full sequence-by-FFN tensor when only one row is needed.
93. Reuse scratch buffers when their lifetimes do not overlap.
94. Avoid unused residual copies and duplicate activation buffers.
95. Set the first demonstration maximum sequence length conservatively for the no-PSRAM ESP32.
96. Measure static RAM use and the runtime heap after each material buffer change.
97. Keep the complete app, tokenizer, and embedded model within 4 MB flash.
98. Validate the actual partition layout and final app binary size at build time.
99. Re-measure the largest block in the BERT firmware; the prior 168 KiB result came from a different app.
100. If memory fails, report the measurement and revise buffers before flashing again.

## Dataset and later classifier work
101. The current dataset is in `data/data_v5_leakage_controlled`.
102. It contains 24,000 train, 3,000 validation, and 3,000 test records.
103. Each `output` is a structured object with an `intent` field and parameter fields.
104. `model/label_map.json` lists intent names only.
105. When training an intent head, extract `output["intent"]` explicitly.
106. Do not cast the entire output object to a string as an intent label.
107. An intent-only head is an intermediate experiment, not the end goal.
108. The final parser needs program, temperature, spin, timing, options, and constraints.
109. Preserve provenance fields and distinguish user-specified from inferred values.
110. Do not report synthetic test accuracy as real-user accuracy.
111. Add real phrasing and noisy-input evaluation before product conclusions.
112. Keep all control decisions outside the language model.
    A trained BERT-tiny head must be evaluated on the entire canonical command,
    not inferred from an intent-only score or a hand-written test fixture.
    For QAT, match the candidate rowwise INT4 export exactly, including embedding
    matrices; retain FP32 activations, vector parameters, and field heads.
    Save FP32 master weights for continuation and identify QAT checkpoints;
    default prediction must apply their documented inference quantization.
    Compare QAT with continued FP32 training from the same checkpoint and budget.
    Select checkpoints on quantized validation results, never on test results.
    Existing synthetic test scores have informed development; record that fact
    and obtain fresh held-out real phrasing before claiming real-user accuracy.

## Repository workflow
113. Read this file, the README, and relevant source before changing architecture.
114. Check `git status` before edits and preserve unrelated user work.
115. The user moved planning documents into `doc/`; preserve that organization.
116. Keep generated model binaries ignored unless the user explicitly chooses to publish them.
117. Do not commit or push to GitHub until the user requests it.
118. Build and run appropriate checks after changes.
119. Distinguish host validation, firmware build, flash, and physical execution in reports.
120. Never claim a board was flashed or measured without a captured device result.
121. Keep output logs and test commands sufficient to reproduce a result.
122. Prefer small, reviewable changes with a clear reason and validation evidence.
123. Update the README when commands, hardware target, layout, or milestone status change.
124. The prior S2-target image was rejected by esptool because COM5 is an original ESP32.
125. Use an explicit `-p` port only after observing the board's port.
    Before flashing, confirm the image target is `esp32` and the connected chip is ESP32.
    Use the manual BOOT/EN sequence if automatic download mode fails.
126. Avoid destructive flash erase unless needed and authorized.
127. Keep source files portable and avoid absolute local install paths.
128. If a dependency download fails, state the exact missing artifact and retry through approved access.
129. If the board is not connected, finish host and build validation and report the device gap.
130. If the first firmware is too large, measure sections before changing model scope.
131. Preserve the 30,522-token source vocabulary for full-model phase-one tests.
132. Do not quietly use a pruned or fine-tuned checkpoint in a pretrained baseline.

## Progress log
The current authorized recovery stage uses `data/data_v6_natural_grouped` for
Gemma teacher fine-tuning on Colab. Preserve v5 as the earlier baseline.
Read the v6 dataset README for the explicit-settings annotation policy.
Require passing positive/rejection audits and matching hashes before training.
Never expose split, template, evidence spans, or gold outputs as input features.
Train on TRAIN only; select checkpoints on validation loss before test generation.
Never silently truncate training prompts or completions. Record token lengths.
The existing user phrases and teacher screen are known development diagnostics.
Do not claim zero possible semantic leakage or real-user accuracy from synthetic audits.
Do not distill or deploy until the fine-tuned teacher has measured acceptable semantics.

As you complete a task, create or update a file named PROGRESS.md in the root directory. Document a concise summary of the actions taken, files modified, and verification steps performed in reverse chronological order.
Record unfinished device checks as pending; do not turn a host or build result into a claim of on-board success.

## Definition of done for the current milestone
133. The exporter downloads or loads the exact pretrained checkpoint.
134. It emits a packed INT4 binary and matching C metadata.
135. Its metadata passes offset, size, and tensor-presence checks.
136. Host floating-point and INT4 outputs are recorded for fixed examples.
137. The firmware builds for `esp32` with the generated model binary.
138. The final app fits the 4 MB partition layout.
139. The ESP32 boots and detects the complete model data.
140. It tokenizes a fixed ASCII sentence with reference token IDs.
141. It runs both encoder layers and the pooler on real pretrained weights.
142. Device output is compared numerically to the host INT4 reference.
143. ESP32 free heap, largest block, model size, and latency are logged.
144. Any missing item is reported as incomplete rather than inferred from earlier work.

## Reference material
145. `doc/context.md` is the detailed record of the earlier original-ESP32 experiments.
146. `doc/dataset-context.md` records synthetic dataset development.
147. `doc/Proposed Architecture.md` defines the planned control-system boundaries.
148. `doc/SLM.docx` records a separate embedded ML compatibility experiment.
149. The README is the current public project overview and usage guide.
150. Keep the earlier synthetic INT4 results distinct from new BERT inference measurements.
