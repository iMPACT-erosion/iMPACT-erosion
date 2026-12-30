"""One short prediction with explanatory feedback per iMPACT lesson."""
import ipywidgets as w
from IPython.display import display

# Each tuple gives the question, correct option and explanation, distractor and hint.
CHECKS = {
    'Explore 10': ('A fixed plan loses 110 and 80 tonnes in two draws. The best feasible results are 100 and 50 tonnes respectively. What is its maximum regret?',
                   '30 tonnes', 'Compare within each draw. The gaps are 10 and 30 tonnes. The largest missed opportunity occurs in the lower-loss draw.',
                   '110 tonnes', 'That is the worst absolute loss. Subtract the best feasible loss in each draw before taking the maximum.'),
    'Explore 9': ('The cover input scores 0.10 for an untreated orchard. The dummy also scores 0.10. What would you conclude?',
                  'This is consistent with sampling noise.', 'The model ignores extra cover in the untreated plan. Use this negative control to interpret small scores.',
                  'Cover explains 10% of annual loss.', 'PAWN compares distributions. Its distances are not percentages of loss or variance.'),
    'Explore 8': ('Cover reduces loss by 40% and a support practice halves the remaining loss on the same cells. What is the combined local reduction?',
                  '70%', 'Of every 100 tonnes, 60 remain after cover and 30 after the support practice.',
                  '90%', 'Apply the second reduction to the loss remaining after the first measure.'),
    'Explore 7': ('Gross losses are 100 t/yr at baseline, 140 with climate alone, 80 with land use alone and 105 together. What is the interaction?',
                  '−15 t/yr', 'Adding the separate changes gives 120 t/yr. The combined result is 15 t/yr lower, although still above baseline.',
                  '+5 t/yr', 'That is the net change. Compare the combined result with the sum of the two separate changes plus the baseline.'),
    'Explore 6': ('A transition covers 20% of the area and captures 50% of baseline loss. Local C falls by 40%. How much gross loss is avoided across the orchard?',
                  '20%', 'Half the original loss is affected. Multiplying 0.50 by 0.40 gives a 20% reduction.',
                  '8%', 'Weight the local reduction by the selected share of baseline loss. Equal areas can have very different losses.'),
    'Explore 5': ('Annual R stays fixed. Erosivity moves from a month with a soil loss ratio of 0.06 to one with 0.24. What happens to gross loss?',
                  'It rises.', 'Each transferred unit of erosivity now receives four times its former weight. Other months are unchanged.',
                  'It stays fixed.', 'Look at the monthly products of erosivity and soil exposure before adding them.'),
    'Explore 4': ('Daily totals match perfectly on unseen days. Can the corrected series still underestimate R?',
                  'Yes. Rain can be spread across too many intervals.', 'The same daily depth can hide a weaker peak half hour and lower storm energy.',
                  'No. The water balance is exact.', 'Try moving a short burst across an entire hour while keeping the daily total fixed.'),
    'Explore 3': ('Two records have identical monthly depths. Must they give the same mean R?',
                  'No. The peak half hours can differ.', 'Storm energy, peak intensity and which storms qualify can all change.',
                  'Yes. Both have the same annual rainfall.', 'Monthly totals cannot recover the ten-minute sequence used for EI30.'),
    'Explore 2': ('A baseline totals 120 t/yr, including 20 t/yr outside the scenario map. The scenario totals 90 t/yr on the remaining land. What is the paired reduction?',
                  '10%', 'The shared baseline is 100 t/yr. The decrease is 10 t/yr on those same cells.',
                  '25%', 'Remove the 20 t/yr from land absent in the scenario before calculating the percentage.'),
    'Explore 1': ('Every elevation is doubled on the same grid. What happens to D8 drainage at the same outlet?',
                  'The upstream cells stay the same.', 'Every downhill gradient doubles. Their order stays the same, although LS can change.',
                  'The upstream area doubles.', 'The grid spacing and the number of cells have not changed.'),
    'Start 1': ('A month has 20 valid days, 5 wet days and 10 gaps. Estimate wet-day probability.',
                '25%', 'Five wet days divided by 20 observed days gives 0.25.',
                '16.7%', 'That counts the ten missing readings as dry days.'),
    'Start 2': ('A 5 m square cell rises by 0.4 m. What volume does the fill represent?',
                '10 m³', 'Multiply the 25 m² footprint by 0.4 m.',
                '2 m³', 'Use the cell area. One side measures 5 m.'),
    'Start 3': ('A cell receives 60% of a 10-cell contribution and no other inflow. What is its count?',
                '7 cells', 'Six upstream cell equivalents arrive. The receiving cell adds one.',
                '6 cells', 'Remember the area of the cell receiving the flow.'),
    'Start 4': ('An outlet accumulates 800 D8 cells of 5 m by 5 m. What area drains to it?',
                '2 ha', '800 × 25 m² equals 20,000 m².',
                '0.4 ha', 'Multiply by the square of the cell width.'),
    'Start 5': ('A ridge loses 15 t/yr and a hollow gains 15 t/yr. How much leaves this closed field?',
                '0 t/yr', 'The loss is real on the ridge, even though it balances deposition inside the field.',
                '15 t/yr', 'Consider where the displaced soil ended up.'),
    'Start 6': ('Three consecutive 10-minute intervals give 2, 8 and 6 mm. What is their 30-minute intensity?',
                '32 mm/h', 'The total depth is 16 mm over half an hour.',
                '96 mm/h', 'Sum depths before dividing by the duration of the entire window.'),
    'Start 7': ('Sand is 40% of the soil. One quarter of that sand is very fine. What VFS enters the equation?',
                '10%', 'The whole-soil fraction is 0.40 × 0.25.',
                '25%', 'Express the result relative to the mass of the whole soil.'),
    'Start 8': ('On a uniform slope with m = 0.5, how does doubling plot length change L?',
                'It multiplies L by about 1.41.', 'The length ratio is raised to the power 0.5.',
                'It doubles L.', 'That would require an exponent of one.'),
    'Start 9': ('C falls by 50% and P by 30%. What is the combined reduction?',
                '65%', '0.50 × 0.70 leaves 35% of the original loss.',
                '80%', 'The second reduction acts on the remaining loss.'),
    'Start 10': ('A treated strip accounts for 30% of gross loss. C falls by 40% there. How much is avoided overall?',
                 '12%', 'Multiply the original loss share by the proportional cut.',
                 '40%', 'The untreated cells retain their original loss.'),
    'Start 11': ('100 t/yr enter the hillslope budget, 40 deposit there and 15 stay in the channel. What leaves?',
                 '45 t/yr', 'Hillslopes deliver 60 t/yr and the channel retains another 15.',
                 '60 t/yr', 'That is delivery to the channel. What happens before the gauge?'),
    'Test 1': ('Two plans have equal sample counts. Which check addresses representation of rare steep terrain?',
               'Compare sample and population slope distributions.', 'Inspect the upper tail and identify any missing terrain classes.',
               'Choose the shortest walking route.', 'Travel distance measures effort. Consider which conditions the visits cover.'),
    'Test 2': ('With IDW power 2, one sample is twice as far as another. What is its relative weight?',
               'One quarter', 'The distance ratio is squared before inversion.',
               'One half', 'That is the ratio for power one.'),
    'Test 3': ('Total variance is 25 and the mean within-subset variance is 9. What is the between-subset SD?',
               '4', 'Subtract the variance components and take the square root of 16.',
               '16', 'The remaining variance is 16. The question asks for its standard deviation.'),
    'Test 4': ('A tracer indicates net deposition. How should you use it in a comparison with RUSLE?',
               'Retain the sign and examine the process mismatch.', 'Redistribution can include deposition. RUSLE predicts gross sheet and rill loss.',
               'Take its absolute value as erosion.', 'Changing the sign reverses the physical interpretation.'),
    'Test 5': ('A year has half the reference MFI. What is the proxy R if the reference R is 700?',
               '350', 'This experiment scales reference R by the ratio of MFI values.',
               '700', 'The reference is fixed, but the annual multiplier changes.'),
    'Test 6': ('Every estimate is 5 units too high and observations vary. Can correlation still be one?',
               'Yes', 'An additive offset preserves correlation. Bias and RMSE reveal the error.',
               'No', 'Consider a straight line parallel to the one-to-one line.'),
    'Test 7': ('200 of 1,000 draws exceed a threshold. What is the estimated exceedance probability?',
               '20%', 'Divide the exceedance count by the full number of draws.',
               '25%', 'The denominator includes both exceedances and non-exceedances.'),
    'Test 8': ('A PAWN score overlaps the dummy range. What should you do before ranking that input?',
               'Check stability across sample sizes and seeds.', 'Sampling variation can produce non-zero scores even for the dummy.',
               'Declare that its effect is exactly zero.', 'An unstable score cannot establish the absence of an effect.'),
    'Test 9': ('If P halves and other inputs stay fixed, how must C change to preserve the same prediction?',
               'Double C if it remains feasible.', 'The product C × P must stay constant.',
               'Halve C too.', 'Halving both factors would leave one quarter of the prediction.'),
    'Test 10': ('You adjusted C after inspecting eastern errors. Can the same east points still provide an independent final test?',
                'No', 'They have influenced the model. Reserve fresh data for an independent assessment.',
                'Yes', 'Consider every decision that used the eastern observations.')
}


def checkpoint(lesson):
    question, answer, why, other, hint = CHECKS[lesson]
    options = [answer, other]
    if int(lesson.split()[1]) % 3 != (1 if lesson.startswith('Start') else 2):
        options.reverse()
    choice = w.RadioButtons(options=options, index=None, layout=w.Layout(width='100%'))
    feedback = w.HTML()
    def explain(change):
        feedback.value = ('<b>Correct.</b> '+why if choice.value == answer else '<b>Try again.</b> '+hint)
    choice.observe(explain,names='value')
    display(w.VBox([w.HTML('<b>'+question+'</b>'), choice, feedback]))
    return choice
