%%  SETTINGS
filename = 'TEB1103 Semester May 2025 Cleaned Data.xlsx';


%%  1) READ DATA (SAFEST)
T = readtable(filename, "VariableNamingRule","preserve");

% Map the column numbers to the sheet:
colTest   = 3;  % Test(100%)
colAssign = 5;  % Assignment(100%)
colAttend = 7;  % Attendance(100%)
colFinal  = 9;  % Performance(100%)

% Extract numeric data
X_raw = T{:, [colAttend colAssign colTest]};  % input [Attend Assign Test]
y_raw = T{:, colFinal};                       % output Final Performance

% Remove invalid rows (cleaning)
valid = ~any(isnan(X_raw),2) & ~isnan(y_raw);
X = X_raw(valid,:);
y = y_raw(valid);

% ANFIS input matrix: [Attend Assign Test FinalGrade]
data = [X y];


%%  2) TRAIN/TEST DATA SPLITTING
% Splits the data, 70% for training, 30% for testing
rng(1);
n = size(data,1);
idx = randperm(n);

nTrain = round(0.7*n);
trainData = data(idx(1:nTrain), :);
testData  = data(idx(nTrain+1:end), :);


%%  3) CREATE INITIAL SUGENO FIS (Grid Partition)
% Sets basic fuzzy logic before refining during training
opt = genfisOptions("GridPartition");
opt.NumMembershipFunctions = 3;
opt.InputMembershipFunctionType = "gaussmf";

initialFIS = genfis(trainData(:,1:3), trainData(:,4), opt);


%%  4) TRAIN ANFIS
% Training using input/output given, refines the sugeno fis
options = anfisOptions;
options.InitialFIS = initialFIS;
options.EpochNumber = 50;
options.DisplayANFISInformation = 1;
options.DisplayErrorValues = 1;
options.DisplayStepSize = 1;
options.DisplayFinalResults = 1;

[trainedFIS, trainError] = anfis(trainData, options);


%%  5) FIX INPUT RANGES 
% Because ANFIS shrinks the ranges to the training data if not fixed
for i = 1:3
    trainedFIS.Inputs(i).Range = [0 100];
end


%%  6) TEST MODEL PERFORMANCE
% Uses the 30% testing data earlier to test performance
% Compares the 30% data between ANFIS and baseline
% held-out test set = 30% testing data
Xtest = testData(:,1:3);
ytest = testData(:,4);

% ANFIS prediction on held-out test set
yhat_test = evalfis(trainedFIS, Xtest);

% Baseline prediction on held-out test set
% formula = (0.2 × Att) + (0.3 × Asgnmt) + (0.5 × Test))
baseline_test = 0.2*Xtest(:,1) + 0.3*Xtest(:,2) + 0.5*Xtest(:,3);

% Compute mean absolute error (MAE) of ANFIS and baseline model
% to avg absolute difference between predicted and actual performance
MAE_test_ANFIS    = mean(abs(ytest - yhat_test));
MAE_test_Baseline = mean(abs(ytest - baseline_test));

% Table comparison of MAE for ANFIS vs Baseline
fprintf("\n=== Held-out 30%% Test Set MAE ===\n");
fprintf("ANFIS   MAE (test):    %.4f\n", MAE_test_ANFIS);
fprintf("Baseline MAE (test):   %.4f\n\n", MAE_test_Baseline);


%%  7) APPLY MODEL TO FULL DATASET
% Test full dataset using the trained model
yhat_full = evalfis(trainedFIS, X);
baseline_full  = 0.2*X(:,1) + 0.3*X(:,2) + 0.5*X(:,3);

%%  8) LINGUISTIC CONVERSION (SAFE VERSION)
% Change the ANFIS predicted score into linguistic
LingPredict = strings(length(yhat_full),1);

for i = 1:length(yhat_full)
    v = yhat_full(i);
    if v < 50
        LingPredict(i) = "Low";
    elseif v < 75
        LingPredict(i) = "Medium";
    else
        LingPredict(i) = "High";
    end
end

% Change the baseline predicted score into linguistic
BaselineLingPredict = strings(length(baseline_full),1);
for i = 1:length(baseline_full)
    v = baseline_full(i);
    if v < 50
        BaselineLingPredict(i) = "Low";
    elseif v < 75
        BaselineLingPredict(i) = "Medium";
    else
        BaselineLingPredict(i) = "High";
    end
end



%%  9) WRITE PREDICTIONS BACK TO EXCEL
% Update excel sheet

% Prepare new columns in the original table
T.ANFISPredictedPerformance     = nan(height(T),1);       
T.ANFISLinguisticPrediction     = strings(height(T),1);   
T.BaselinePredicted        = nan(height(T),1);       
T.BaselineCategory         = strings(height(T),1);   

% Write ANFIS + Baseline results for only the valid/clean rows
T.ANFISPredictedPerformance(valid) = yhat_full;             
T.ANFISLinguisticPrediction(valid) = LingPredict;           
T.BaselinePredicted(valid)    = baseline_full;         
T.BaselineCategory(valid)     = BaselineLingPredict;   

% Persist to Excel (same file, Sheet 1)
writetable(T, filename, "Sheet", 1);

disp("Excel updated with ANFIS predictions + ANFIS linguistic categories + Baseline predictions + Baseline linguistic categories");


%%  10) SAVE TRAINED FIS
% Saves all the MFs and Rules into a .fis file
writeFIS(trainedFIS, "student_performance_anfis.fis");
disp("ANFIS model saved as student_performance_anfis.fis");

%%  11) PLOTS FOR REPORT

% Plot actual vs predicted score
figure;
plot(ytest,'o-','LineWidth',1.5); hold on;
plot(yhat_test,'*-','LineWidth',1.5);

legend('Actual','Predicted');
xlabel('Test Sample');
ylabel('Coursework Grade (%)');
title('Actual vs ANFIS Predicted Coursework Grades (Held-Out Test Set)');
grid on;


% Comparison figure on held-out test set (ANFIS vs Baseline)
figure;
plot(yhat_test,'r-','LineWidth',1.2); hold on;
plot(baseline_test,'b-','LineWidth',1.2);
legend('FuzzyPrediction (ANFIS)','BaselinePrediction','Location','best');
xlabel('Test Sample'); ylabel('Predicted Score (%)');
title('Comparison of Fuzzy vs Baseline Predictions (Held-Out Test Set)');
grid on;


% Surface plots
figure;
gensurf(trainedFIS, [1 2]);
title('Attendance vs Assignment');

figure;
gensurf(trainedFIS, [1 3]);
title('Attendance vs Test');

figure;
gensurf(trainedFIS, [2 3]);
title('Assignment vs Test');

% Plot membership functions
figure('Name','Input1 (Attendance) - Gaussian MFs'); 
plotmf(trainedFIS,'input',1); grid on; xlim([0 100]);

figure('Name','Input2 (Assignment) - Gaussian MFs'); 
plotmf(trainedFIS,'input',2); grid on; xlim([0 100]);

figure('Name','Input3 (Test) - Gaussian MFs'); 
plotmf(trainedFIS,'input',3); grid on; xlim([0 100]);
