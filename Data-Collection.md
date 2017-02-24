## Introduction
Football is abundant with statistics to leverage, from touchdowns to yards to fumbles, all culminating to single fantasy football score per game for each player. The sheer volume and variability in the data make patterns difficult to spot simply from ESPN. Therefore, I decided to begin mining this data in order to perform analytics and machine learning to gain valuable insights and quickly spot patterns. 

## Projected Points
The first step in this process was deciding what data I wanted to collect. My original thought detailed a process to mine player fantasy projection data from multiple sites (ESPN, Yahoo, NFL, etc.). The plan involved using projected touchdowns, yards, etc. to predict actual player season outcomes; however, this plan would not work for a few reasons. 

1. These stats were just projections from analysts and did not really reflect season performance
1. The projections simply assumed players would stay healthy and play a full season
1. I had no insight about how these projections were generated and for all I knew, the data generation process could change year after year, drastically changing my results without my knowledge. 
1. There was also not nearly enough data to properly train a model

Therefore, I decided to instead use projection data for analytics purposes in order to better inform my draft choices and I would save Machine Learning for other inputs since it would be impractical in this scenario. I also decided to use the points per game metric instead of the total season points since injuries prediction will be detailed in a separate blog post. I ended up writing a scrap script to parse the ESPN projections data site (http://games.espn.com/ffl/tools/projections?display=alt) and was able to generate data for the top 300 or so players from 2015 and 2016. 
2016 player projections:
```
Name,Position,Rank,Team,RUSH,RUSHYDS,RUSHTD,REC,RECYDS,RECTD,C,A,PASSYDS,PASSTD,INT,PTS
Antonio Brown,WR,1,Pit,3.9,25,0.1,131.7,1743.6,10.1,0,0,0,0,0,242.2
Odell Beckham Jr.,WR,2,NYG,0,0,0,100.5,1501.9,9.4,0,0,0,0,0,205.6
Adrian Peterson,RB,3,Min,306.3,1454.9,9.9,28.8,222.7,0.8,0,0,0,0,0,225
Julio Jones,WR,4,Atl,0,0,0,126.3,1758.6,7.4,0,0,0,0,0,217.6
Todd Gurley,RB,5,LA,307,1327.8,10.7,38.4,311.2,0.9,0,0,0,0,0,228.5
Ezekiel Elliott,RB,6,Dal,265.7,1183.8,8.2,51.1,435.3,1.9,0,0,0,0,0,218.3
```

## Season Performance
The next step was retrieving actual total season statistics for players(ex. touchdowns, yards, receptions, etc.). This data was readily available at http://www.pro-football-reference.com in csv format, which made me extremely happy. I was able to easily copy and paste this data into csv files for consumption. There was a slight issue in the names in terms of data quality (ex. Ezekiel Elliott was cited as Ezekiel Elliott*+\ElliEz00), but this was easily fixed with a data cleaning python script. The dataset also included a field for number of games played so I could easily write a script to generate a field for fantasy points per game.
2016 Receiving Season Performance:
```
Rk,Name,Tm,Age,Pos,G,GS,Tgt,Rec,Ctch%,Yds,Y/R,TD,Lng,R/G,Y/G,Fmb
1,Larry Fitzgerald,ARI,33,WR,16,16,150,107,71.3%,1023,9.6,6,33,6.7,63.9,2
2,Antonio Brown,PIT,28,WR,15,15,154,106,68.8%,1284,12.1,12,51,7.1,85.6,0
3,Odell Beckham,NYG,24,WR,16,16,169,101,59.8%,1367,13.5,10,75,6.3,85.4,3
4,Julian Edelman,NWE,30,WR,16,13,159,98,61.6%,1106,11.3,3,77,6.1,69.1,3
5,Jordy Nelson,GNB,31,WR,16,16,152,97,63.8%,1257,13.0,14,60,6.1,78.6,1
```

## Fantasy Season Performance
The next data set I went after was the fantasy season total points scored. I could have generated these values from the Season Performance data set but that was unneccesary. The data for standard fantasy scoring was again readily available at http://www.pro-football-reference.com in csv format. I was able to download this data and then write a simple transform python script to get the ppr scoring formats. The dataset also included a field for the number of games played so I could easily write a script to generate a field for fantasy points per game. The data set had the same data quality issue with player names as the season performance data but I was able to fix this issue with the same python script. 
2016 Fantasy Season Performance:
```
,Unnamed: 0,Rk,Name,Tm,FantPos,Age,G,GS,Cmp,Att,Yds,TD,Int,Att.1,Yds.1,Y/A,TD.1,Tgt,Rec,Yds.2,Y/R,TD.2,FantPt,DKPt,FDPt,VBD,PosRank,OvRank,FantPtpg
0,0,1,Aaron Rodgers,GNB,QB,33.0,16,16,401,610,4428,40,7,67,369,5.51,4,0,0,0,,0,382.0,397.0,387.0,114.0,1,3.0,23.88
1,1,2,Matt Ryan,ATL,QB,31.0,16,16,373,534,4944,38,7,35,117,3.34,0,0,0,0,,0,355.0,362.5,354.5,88.0,2,9.0,22.19
2,2,3,Drew Brees,NOR,QB,37.0,16,16,471,673,5208,37,15,23,20,0.87,2,0,0,0,,0,336.0,354.3,347.3,68.0,3,15.0,21.0
3,3,4,David Johnson,ARI,RB,25.0,16,16,0,0,0,0,0,293,1239,4.23,16,120,80,879,10.99,4,328.0,416.8,367.8,191.0,1,1.0,20.5
4,4,5,Andrew Luck,IND,QB,27.0,15,15,346,545,4240,31,13,64,341,5.33,2,0,0,0,,0,310.0,331.7,320.7,42.0,4,25.0,20.67
5,5,6,Kirk Cousins,WAS,QB,28.0,16,16,406,606,4917,25,12,34,96,2.82,4,0,0,0,,0,306.0,318.3,312.3,38.0,5,29.0,19.12
```

## Game by Game fantasy performance 

 

## Next Steps
Now that all of the data is collected, I will begin analyzing this data. I will begin by identifying good and bad players to draft from the 2015 and 2016 seasons and see if this quantity is predictable. I am also interested in exploring the VBD statistic available in the pro football reference data sets. 