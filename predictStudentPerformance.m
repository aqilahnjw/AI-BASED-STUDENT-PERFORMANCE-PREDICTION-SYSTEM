function [label, score] = predictStudentPerformance(attend, assign, testmark)
% Simple wrapper for ANFIS model used by Python
% Inputs: attendance, assignment, test mark (all 0–100)
% Outputs:
%   label - "At-Risk", "Average", or "Good"
%   score - numeric predicted coursework mark

    % Load the saved ANFIS model
    fis = readfis("student_performance_anfis.fis");

    % Evaluate model
    score = evalfis(fis, [attend assign testmark]);

    % Map numeric score to linguistic label
    if score < 50
        label = "At-Risk";
    elseif score < 75
        label = "Average";
    else
        label = "Good";
    end
end
